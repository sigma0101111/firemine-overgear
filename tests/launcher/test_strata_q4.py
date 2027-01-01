"""The strata-q4 engine (upstream Strata v0.2.31 on Qwen4-35B-A3B): its adapter (run config, argv, options, the prepared files),
the tool that prepares them, its configuration and the way the Control Center starts it. The matrix row is in test_matrix.py."""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from firemine import benchdb, classify, config, engines, httpd, matrix, registry, strata_q4_prep, supervisor
from firemine.engines import StrataQ4Adapter, base
from firemine.engines import strata_q4 as q4
from firemine.supervisor import free_port

from . import fixtures, helpers, ports

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def shard(self, model, number=2):
        return model["path"].replace("-00001-of-", "-%05d-of-" % number)


class AdapterTest(Case):
    def test_run_config_and_argv(self):
        adapter = helpers.q4_adapter(self.dir)
        model = helpers.q4_model(self.dir)
        spec = adapter.build_launch(model, {"max_context": 524288}, 18200)
        path = adapter.config_path(model["id"])
        self.assertEqual(path, os.path.join(self.dir, "state", "run", "strata-q4-%s.json" % model["id"]))
        server = os.path.join(adapter.root, "terminal", "serve", "server.py")
        self.assertEqual(spec.argv, [adapter.python, server, "--engine", "strata", "--config", path, "--port", "18200",
                                     "--host", "127.0.0.1", "--no-api-key", "--offline"])
        self.assertEqual(spec.cwd, adapter.root)
        self.assertEqual(list(spec.files), [path])
        beside = os.path.join(self.dir, "strata")
        config_ = json.loads(spec.files[path])
        self.assertEqual(config_, {
            "exe": os.path.abspath(adapter.exe),
            "args": ["--pack", beside + "/pack", "--native", beside + "/trunk40.gguf", "--native-dense-gguf", beside + "/trunk40.gguf",
                     "--ple-gguf", self.shard(model), "--expert-profile", beside + "/expert-profile-40x256.bin",
                     "--expert-cache", "auto", "--prefill", "4096", "--kv", "q4_0", "--ple-io", "mmap",
                     "--max-context", "524288", "--kv-resident", "32768",
                     "--mtp", beside + "/rt", "--spec", "4", "--spec-min-p", "0.5"],
            "cwd": adapter.root, "tokenizer": beside + "/pack/tokenizer", "model_name": model["id"], "host": "127.0.0.1",
            "gpu": 0, "backend": "hip", "arch": "qwen4exp_q4_lite",
            "env": {"GPU_PINNED_MIN_XFER_SIZE": "1048576", "STRATA_ENGINE_NICE": "0", "STRATA_ROUTE_WIN": "1"},
            "log": os.path.join(self.dir, "state", "logs", "strata-q4-engine-%s.log" % model["id"])})
        self.assertNotIn("port", config_)  # --port is always on the command line
        self.assertNotIn("drafting", config_)  # the DFlash2 pack is Flash-Next's
        for flavour in ("STRATA_ROUTE_PRIOR", "STRATA_HIPBLASLT_TUNING", "STRATA_HC_UPMIX", "STRATA_PREFILL_CPU_SHARE"):
            self.assertNotIn(flavour, config_["env"])  # measured on Flash-Next only
        self.assertEqual(spec.env_set, {})

    def test_the_ple_table_is_read_from_the_shard_that_holds_it(self):
        adapter = helpers.q4_adapter(self.dir)
        model = helpers.q4_model(self.dir)
        self.assertEqual(model["descriptor"]["ple_file"], self.shard(model))  # not shard 1, which the engine refuses
        args = adapter.engine_args(model["descriptor"], {})
        self.assertEqual(args[args.index("--ple-gguf") + 1], self.shard(model))
        single = os.path.join(self.dir, "single")
        os.makedirs(single)
        one = helpers.q4_model(single, shards=1)
        args = adapter.engine_args(one["descriptor"], {})
        self.assertEqual(args[args.index("--ple-gguf") + 1], one["path"])

    def test_options_and_extra_args(self):
        adapter = helpers.q4_adapter(self.dir, extra_args=["--ple-io", "direct", "--spec", "6"])
        model = helpers.q4_model(self.dir)

        def args(options):
            return adapter.engine_args(model["descriptor"], options)

        def value(options, flag):
            found = args(options)
            return found[found.index(flag) + 1] if flag in found else None

        self.assertEqual(args({})[-4:], ["--ple-io", "direct", "--spec", "6"])  # the config's flags come last: the engine takes the last
        self.assertIsNone(value({}, "--max-context"))  # the engine's own default
        self.assertEqual(value({"kv": "int8"}, "--kv"), "int8")
        self.assertEqual(value({"vram_reserve_mib": 3072}, "--vram-reserve-mib"), "3072")
        self.assertIsNone(value({}, "--vram-reserve-mib"))
        self.assertEqual((value({"expert_cache": "7000"}, "--expert-cache"), value({"prefill": "auto"}, "--prefill")), ("7000", "auto"))
        self.assertEqual(value({"spec": 6}, "--spec"), "6")
        self.assertEqual(value({}, "--spec-min-p"), "0.5")
        self.assertEqual(adapter.run_config(model, {"gpu": 1})["gpu"], 1)
        self.assertEqual(adapter.check_options({"max_context": 262144, "kv": "k8v4", "kv_resident": 0, "spec": 2, "gpu": 0,
                                                "expert_cache": "auto", "prefill": "4096", "vram_reserve_mib": 512}),
                         {"max_context": 262144, "kv": "k8v4", "kv_resident": 0, "spec": 2, "gpu": 0,
                          "expert_cache": "auto", "prefill": "4096", "vram_reserve_mib": 512})
        for bad in ({"max_context": -1}, {"kv": "fp8"}, {"spec": 1}, {"spec": True}, {"drafter": "dflash3"}, {"gpu_layers": 3},
                    {"expert_cache": 7000}, {"resident_experts": True}, {"conversation_cache_mib": 1024}):  # the last two are the row's
            with self.assertRaises(ValueError, msg=bad):
                adapter.check_options(bad)
        self.assertEqual(adapter.check_options({"drafter": "dflash2"}), {"drafter": "dflash2"})
        self.assertEqual(adapter.check_options({"drafter": "mtp"}), {"drafter": "mtp"})

    def test_k_v_streaming_only_past_the_cells_kept(self):
        adapter = helpers.q4_adapter(self.dir)  # kv_resident_cells 32768
        model = helpers.q4_model(self.dir)

        def resident(options):
            args = adapter.engine_args(model["descriptor"], options)
            return args[args.index("--kv-resident") + 1] if "--kv-resident" in args else None

        self.assertEqual(resident({"max_context": 524288}), "32768")
        self.assertIsNone(resident({"max_context": 16384}))  # the whole K/V fits in the cells kept
        self.assertIsNone(resident({"max_context": 32768}))
        self.assertEqual(resident({}), "32768")  # no context named: the engine's own, the largest the model has
        self.assertEqual(resident({"max_context": 524288, "kv_resident": 65536}), "65536")  # a start option wins
        self.assertIsNone(resident({"max_context": 524288, "kv_resident": 0}))  # 0: the whole K/V in VRAM
        off = helpers.q4_adapter(self.dir, kv_resident_cells=0)
        self.assertNotIn("--kv-resident", off.engine_args(model["descriptor"], {"max_context": 524288}))

    def test_constructor_checks(self):
        adapter = helpers.q4_adapter(self.dir)
        args = (adapter.exe, adapter.python, adapter.root, self.dir)
        self.assertEqual((adapter.kv_type, adapter.kv_resident_cells, adapter.spec, adapter.dflash2_spec, adapter.port_base),
                         ("q4_0", 32768, 4, 8, ports.port_base("strata-q4")))
        for bad in ({"kv_type": "q8"}, {"kv_resident_cells": -1}, {"kv_resident_cells": True}, {"spec": 1}, {"spec": 4.0},
                    {"dflash2_spec": 1}, {"dflash2_spec": 8.0}, {"env": {"A": 1}}):
            with self.assertRaises(ValueError, msg=bad):
                StrataQ4Adapter(*args, **bad)

    def test_environment(self):
        adapter = helpers.q4_adapter(self.dir, env={"STRATA_X": "1", "STRATA_ENGINE_NICE": "5", "GONE": None})
        model = helpers.q4_model(self.dir)
        spec = adapter.build_launch(model, {}, 18200)
        engine_env = json.loads(spec.files[adapter.config_path(model["id"])])["env"]
        self.assertEqual(engine_env, {"GPU_PINNED_MIN_XFER_SIZE": "1048576", "STRATA_ENGINE_NICE": "5", "STRATA_ROUTE_WIN": "1", "STRATA_X": "1"})
        self.assertEqual(spec.env_set, {"STRATA_X": "1", "STRATA_ENGINE_NICE": "5", "GONE": None})  # recorded with the launch
        self.assertEqual(spec.env["PATH"], os.environ["PATH"])

    def test_null_removes_a_variable(self):
        """`null` in strata_q4.env removes the variable, as for the other engines: upstream's server turns a null of the run config into
        the string "None" and hands its own environment on to the engine, so it must be absent from both."""
        adapter = helpers.q4_adapter(self.dir, env={"GONE": None, "GPU_PINNED_MIN_XFER_SIZE": None, "STRATA_X": "1"})
        model = helpers.q4_model(self.dir)
        with mock.patch.dict(os.environ, {"GONE": "the launcher's", "GPU_PINNED_MIN_XFER_SIZE": "7", "KEPT": "yes"}):
            spec = adapter.build_launch(model, {}, 18200)
        run_config = json.loads(spec.files[adapter.config_path(model["id"])])
        self.assertEqual(run_config["env"], {"STRATA_ENGINE_NICE": "0", "STRATA_ROUTE_WIN": "1", "STRATA_X": "1"})  # no null, and a default of ours can go too
        self.assertNotIn(None, run_config["env"].values())
        for name in ("GONE", "GPU_PINNED_MIN_XFER_SIZE"):
            self.assertNotIn(name, spec.env)  # what the server inherited from the launcher, the engine would inherit from it
        self.assertEqual(spec.env["KEPT"], "yes")
        self.assertEqual(spec.env_set, {"GONE": None, "GPU_PINNED_MIN_XFER_SIZE": None, "STRATA_X": "1"})
        self.assertNotIn("STRATA_X", spec.env)  # the server's own environment is the launcher's; the run config carries the settings

    def test_is_built_needs_the_binary_the_python_and_the_checkout(self):
        adapter = helpers.q4_adapter(self.dir)
        self.assertTrue(adapter.is_built())
        self.assertEqual(adapter.describe()["built"], True)
        self.assertEqual(adapter.describe()["spec"], 4)
        os.remove(adapter.server)
        self.assertFalse(adapter.is_built())
        for attribute in ("exe", "python"):
            adapter = helpers.q4_adapter(self.dir)
            setattr(adapter, attribute, os.path.join(self.dir, "missing"))
            self.assertFalse(adapter.is_built(), attribute)


class PreparedFilesTest(Case):
    def test_missing_files_stop_the_start_and_say_what_to_run(self):
        adapter = helpers.q4_adapter(self.dir)
        model = helpers.q4_model(self.dir, prepared=False)
        problem = adapter.preparation(model["descriptor"])
        self.assertIn("strata/trunk40.gguf is missing", problem)
        self.assertIn("scripts/strata-q4-prep.sh %s" % model["path"], problem)
        with self.assertRaisesRegex(FileNotFoundError, "strata-q4-prep.sh"):  # reported as a launch failure
            adapter.build_launch(model, {}, 18200)
        self.assertFalse(os.path.exists(adapter.config_path(model["id"])))

    def test_every_file_counts(self):
        adapter = helpers.q4_adapter(self.dir)
        model = helpers.q4_model(self.dir)
        self.assertIsNone(adapter.preparation(model["descriptor"]))
        paths = q4.prepared_paths(model["descriptor"])
        for relative, text in (("trunk", "trunk40.gguf"), ("profile", "expert-profile-40x256.bin"),
                               ("rt/draft_vocab.bin", "rt/draft_vocab.bin"), ("rt/experts.txt", "rt/experts.txt"),
                               ("pack/native_experts.txt", "pack/")):
            path = paths[relative] if relative in paths else os.path.join(paths["dir"], relative)
            os.rename(path, path + ".away")
            self.assertIn(text, adapter.preparation(model["descriptor"]), relative)
            os.rename(path + ".away", path)
        self.assertIsNone(adapter.preparation(model["descriptor"]))
        open(paths["trunk"], "w").close()  # a trunk of no bytes is one that a stopped run left
        self.assertIn("trunk40.gguf is missing", adapter.preparation(model["descriptor"]))

    def test_a_pack_that_was_not_finished_is_not_ready(self):
        adapter = helpers.q4_adapter(self.dir)
        model = helpers.q4_model(self.dir)
        os.remove(os.path.join(q4.prepared_paths(model["descriptor"])["pack"], "native_experts.txt"))  # published last by iq_pack.py
        self.assertIn("pack/ is missing or unfinished", adapter.preparation(model["descriptor"]))

    def test_a_trunk_older_than_the_model_is_stale(self):
        adapter = helpers.q4_adapter(self.dir)
        model = helpers.q4_model(self.dir)
        later = time.time() + 600
        os.utime(self.shard(model), (later, later))  # a shard that was replaced after the trunk was cut from it
        self.assertIn("trunk40.gguf is older than the model's files", adapter.preparation(model["descriptor"]))
        paths = q4.prepared_paths(model["descriptor"])
        os.utime(paths["trunk"], (later + 1, later + 1))
        self.assertIsNone(adapter.preparation(model["descriptor"]))  # the MTP layer is not cut from the shards: their age says nothing about it

    def test_an_mtp_layer_is_stale_unless_it_names_qwens_pinned_revision(self):
        adapter = helpers.q4_adapter(self.dir)
        model = helpers.q4_model(self.dir)
        paths = q4.prepared_paths(model["descriptor"])
        source = os.path.join(paths["rt"], "source.txt")
        self.assertEqual(open(source).read(), "Qwen/Qwen4-35B-A3B@e45bb9529f2e6c3f4c2c91984926a3e1619f296d\n")
        self.assertFalse(q4.rt_is_stale(model["descriptor"]))
        self.assertIsNone(adapter.preparation(model["descriptor"]))
        for text in ("Qwen/Qwen4-35B-A3B@0123456789abcdef0123456789abcdef01234567\n", "Qwen/Qwen4-35B-A3B@e45bb9529f2e6c3f4c2c91984926a3e1619f296d",
                     "Qwen/Qwen4-35B-A3B@main\n", ""):  # another revision, no newline, a branch, empty
            with open(source, "w") as stream:
                stream.write(text)
            self.assertTrue(q4.rt_is_stale(model["descriptor"]), repr(text))
            self.assertIn("strata/rt/ is not the MTP layer of Qwen's pinned revision", adapter.preparation(model["descriptor"]), repr(text))
            with self.assertRaisesRegex(FileNotFoundError, "strata-q4-prep.sh"):
                adapter.build_launch(model, {}, 18200)  # a start with it is refused: the layer drafts differently
        os.remove(source)  # the layer an earlier preparation cut from blk.40 has none
        self.assertTrue(q4.rt_is_stale(model["descriptor"]))
        self.assertIn("strata/rt/ is not the MTP layer of Qwen's pinned revision", adapter.preparation(model["descriptor"]))
        with open(source, "w") as stream:
            stream.write(q4.MTP_SOURCE_TEXT)
        later = time.time() + 600
        os.utime(self.shard(model), (later, later))
        os.utime(q4.prepared_paths(model["descriptor"])["trunk"], (later + 1, later + 1))
        self.assertIsNone(adapter.preparation(model["descriptor"]))  # whatever the shards' age
        # the draft vocabulary comes from firemine's list, not from the model: its age says nothing either
        os.utime(os.path.join(paths["rt"], "draft_vocab.bin"), (1, 1))
        os.utime(os.path.join(paths["rt"], "dense.bin"), (1, 1))
        self.assertIsNone(adapter.preparation(model["descriptor"]))

    def test_no_file_holds_the_ple_table(self):
        adapter = helpers.q4_adapter(self.dir)
        model = helpers.q4_model(self.dir)
        self.assertIn("per_layer_token_embd.weight", adapter.preparation({**model["descriptor"], "ple_file": None}))

    def test_other_models_are_not_looked_at(self):
        adapter = helpers.q4_adapter(self.dir)
        flash = classify.classify(fixtures.qwen4exp_gguf(self.dir, name="Flash.gguf"))
        self.assertIsNone(adapter.preparation(flash))  # qwen4exp, but not the compiled shape: the matrix's gate says so
        self.assertIsNone(adapter.preparation(classify.classify(fixtures.dense_gguf(self.dir))))
        self.assertFalse(os.path.exists(os.path.join(self.dir, "strata")))

    def test_geometry_problems_name_what_differs(self):
        model = helpers.q4_model(self.dir, prepared=False)
        self.assertEqual(q4.geometry_problems(model["descriptor"]), [])
        flash = classify.classify(fixtures.qwen4exp_gguf(self.dir, name="Flash.gguf"))
        problems = q4.geometry_problems(flash)
        self.assertIn("layers outside the MTP block = 48, expected 40", problems)
        self.assertIn("hidden_size = 2560, expected 2048", problems)
        self.assertIn("nextn_predict_layers is not in the file", problems)


RESIDENT = {"resident_experts": True, "conversation_cache_mib": 2048}  # what the matrix's row gives a model whose experts do not all fit


class ResidentModeTest(Case):
    """A model whose experts do not all fit in the VRAM cache: the resident RAM mode, the PLE table in anonymous RAM, the pack without
    experts.bin, the page cache of the model's files dropped before the start."""

    def setUp(self):
        super().setUp()
        self.adapter = helpers.q4_adapter(self.dir)
        self.model = helpers.q4_model(self.dir)
        self.beside = os.path.join(self.dir, "strata")

    def run_config(self, options, adapter=None):
        spec = (adapter or self.adapter).build_launch(self.model, options, 18200)
        return json.loads(spec.files[(adapter or self.adapter).config_path(self.model["id"])]), spec

    def test_the_start(self):
        config_, spec = self.run_config({**RESIDENT, "max_context": 1048576})
        self.assertEqual(config_["args"], [
            "--pack", self.beside + "/pack-resident", "--native", self.beside + "/trunk40.gguf", "--native-dense-gguf", self.beside + "/trunk40.gguf",
            "--ple-gguf", self.shard(self.model), "--expert-profile", self.beside + "/expert-profile-40x256.bin",
            "--expert-cache", "auto", "--prefill", "4096", "--kv", "q4_0", "--ple-io", "ram",
            "--max-context", "1048576", "--kv-resident", "32768",
            "--mtp", self.beside + "/rt", "--spec", "4", "--spec-min-p", "0.5",
            "--resident-experts", "--adapt-async", "1", "--conversation-cache-mib", "2048", "--adapt-swaps", "24"])
        # the table is read into anonymous RAM (patch 0005): a file-mapped one was evicted by the complement's own reads
        self.assertEqual(config_["env"], {"GPU_PINNED_MIN_XFER_SIZE": "1048576", "STRATA_ENGINE_NICE": "0", "STRATA_ROUTE_WIN": "1", "STRATA_PLE_ANON_RAM": "1"})
        self.assertEqual(config_["tokenizer"], self.beside + "/pack/tokenizer")  # the tokenizer is read by the server, not the engine
        for key in ("drafting", "dflash2", "user_args"):
            self.assertNotIn(key, config_)
        # recorded with the launch: it moves the speed by about 10 %. ENV, the same for every start, is not
        self.assertEqual(spec.env_set, {"STRATA_PLE_ANON_RAM": "1"})
        self.assertEqual(spec.memory_guard, base.MemoryGuard(q4.GUARD_MIN_AVAILABLE_MIB, q4.GUARD_MAX_SWAP_GROWTH_MIB, q4.GUARD_INTERVAL_S))

    def test_a_model_that_fits_keeps_the_start_it_was_measured_with(self):
        config_, spec = self.run_config({"max_context": 524288})
        args = config_["args"]
        self.assertEqual(args[args.index("--pack") + 1], self.beside + "/pack")
        self.assertEqual(args[args.index("--ple-io") + 1], "mmap")
        for flag in ("--resident-experts", "--adapt-async", "--conversation-cache-mib", "--adapt-swaps"):
            self.assertNotIn(flag, args)
        self.assertNotIn("STRATA_PLE_ANON_RAM", config_["env"])
        self.assertEqual(spec.drop_cache, [])  # nothing to drop: the start holds no RAM that the page cache would compete for
        self.assertEqual((spec.env_set, spec.memory_guard), ({}, None))  # and nothing to guard: the start swaps nothing it measured

    def test_the_conversation_cache_is_the_matrix_s_not_the_engine_s(self):
        with self.assertRaisesRegex(ValueError, "conversation_cache_mib"):
            self.adapter.engine_args(self.model["descriptor"], {"resident_experts": True})  # the engine would take MemAvailable's share
        with self.assertRaisesRegex(ValueError, "conversation_cache_mib"):
            self.adapter.engine_args(self.model["descriptor"], {"resident_experts": True, "conversation_cache_mib": 0})
        args = self.adapter.engine_args(self.model["descriptor"], {"resident_experts": True, "conversation_cache_mib": 1024})
        self.assertEqual(args[args.index("--conversation-cache-mib") + 1], "1024")

    def test_the_configs_flags_and_variables_come_last(self):
        adapter = helpers.q4_adapter(self.dir, extra_args=["--adapt-swaps", "12"], env={"STRATA_PLE_ANON_RAM": None, "STRATA_X": "1"})
        config_, spec = self.run_config(RESIDENT, adapter)
        self.assertEqual(config_["args"][-4:], ["--adapt-swaps", "24", "--adapt-swaps", "12"])  # the engine takes the last one
        self.assertEqual(config_["env"], {"GPU_PINNED_MIN_XFER_SIZE": "1048576", "STRATA_ENGINE_NICE": "0", "STRATA_ROUTE_WIN": "1", "STRATA_X": "1"})  # a null removes it
        self.assertEqual(spec.env_set, {"STRATA_PLE_ANON_RAM": None, "STRATA_X": "1"})
        self.assertNotIn("STRATA_PLE_ANON_RAM", spec.env)

    def test_the_page_cache_of_every_file_the_engine_reads_is_dropped_before_the_start(self):
        pack = os.path.join(self.beside, "pack")
        with open(os.path.join(pack, "experts.bin"), "wb") as stream:  # what an engine started with STRATA_ARENA_MMAP=1 left there
            stream.write(b"experts")
        _, spec = self.run_config(RESIDENT)
        wanted = {*self.model["descriptor"]["files"], self.beside + "/trunk40.gguf", self.beside + "/expert-profile-40x256.bin",
                  *(os.path.join(pack, name) for name in ("native_experts.txt", "index.txt", "experts.bin", "tokenizer/vocab.json")),
                  *(os.path.join(self.beside, "rt", name) for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt", "source.txt", "draft_vocab.bin")),
                  *(os.path.join(self.beside, "pack-resident", name) for name in ("native_experts.txt", "index.txt"))}
        self.assertEqual(len(spec.drop_cache), len(set(spec.drop_cache)))
        self.assertEqual(set(spec.drop_cache), wanted)  # the links of pack-resident/ lead to files that are in the list already
        self.assertTrue(set(self.model["descriptor"]["files"]) <= set(spec.drop_cache))
        self.assertEqual(q4.page_cache_files(self.model["descriptor"]), spec.drop_cache)

    def test_the_pack_directory_of_the_resident_mode_has_no_experts_bin_and_the_pack_keeps_its_own(self):
        pack = os.path.join(self.beside, "pack")
        experts = os.path.join(pack, "experts.bin")
        with open(experts, "wb") as stream:
            stream.write(b"engine-written")
        self.assertEqual(q4.resident_pack_names(self.model["descriptor"]), ["index.txt", "native_experts.txt", "tokenizer"])
        self.assertIsNone(q4.resident_pack_problem(self.model["descriptor"]))
        self.assertNotIn("experts.bin", os.listdir(os.path.join(self.beside, "pack-resident")))
        self.assertTrue(os.path.isfile(experts))  # a model file of the user's: the launcher never deletes it
        # the links are the pack's files: the engine reads the tokenizer and the index through them
        self.assertTrue(os.path.isfile(os.path.join(self.beside, "pack-resident", "tokenizer", "vocab.json")))
        self.assertIsNone(classify.check_pack(os.path.join(self.beside, "pack-resident"))[0])

    def test_the_links_are_looked_at_with_the_rest_of_the_files(self):
        descriptor, adapter = self.model["descriptor"], helpers.q4_adapter(self.dir)
        links = os.path.join(self.beside, "pack-resident")
        self.assertIsNone(adapter.preparation(descriptor))
        os.remove(os.path.join(links, "index.txt"))
        self.assertIn("strata/pack-resident/ does not match strata/pack/", adapter.preparation(descriptor))
        os.symlink("../pack/index.txt", os.path.join(links, "index.txt"))
        self.assertIsNone(adapter.preparation(descriptor))
        os.remove(os.path.join(links, "index.txt"))  # a copy where a link belongs: it would not follow the pack
        with open(os.path.join(links, "index.txt"), "w") as stream:
            stream.write("# strata pack index")
        self.assertIn("strata/pack-resident/index.txt is not a link to strata/pack/index.txt", adapter.preparation(descriptor))
        os.remove(os.path.join(links, "index.txt"))
        os.symlink("../rt/dense.txt", os.path.join(links, "index.txt"))  # a link to another file
        self.assertIn("is not a link to", adapter.preparation(descriptor))
        shutil.rmtree(links)
        self.assertIn("strata/pack-resident/ is missing", adapter.preparation(descriptor))
        self.assertIn("scripts/strata-q4-prep.sh", adapter.preparation(descriptor))


class DrafterTest(Case):
    """The start option `drafter`: the MTP layer, or the DFlash2 drafter's pack alone."""

    def setUp(self):
        super().setUp()
        self.models = os.path.join(self.dir, "models")
        os.makedirs(self.models)
        self.adapter = helpers.q4_adapter(self.dir, models_dir=self.models)
        self.model = helpers.q4_model(self.dir)
        self.beside = os.path.join(self.dir, "strata")
        self.pack = helpers.make_dflash2_pack(self.model["descriptor"])

    def run_config(self, options, adapter=None):
        adapter = adapter or self.adapter
        return json.loads(adapter.build_launch(self.model, options, 18200).files[adapter.config_path(self.model["id"])])

    def test_dflash2_alone_for_code(self):
        config_ = self.run_config({"drafter": "dflash2", "max_context": 524288})
        vocab = self.beside + "/rt/draft_vocab.bin"
        self.assertEqual(config_["args"], [
            "--pack", self.beside + "/pack", "--native", self.beside + "/trunk40.gguf", "--native-dense-gguf", self.beside + "/trunk40.gguf",
            "--ple-gguf", self.shard(self.model), "--expert-profile", self.beside + "/expert-profile-40x256.bin",
            "--expert-cache", "auto", "--prefill", "4096", "--kv", "q4_0", "--ple-io", "mmap", "--max-context", "524288",
            "--kv-resident", "32768", "--spec", "8", "--mtp-draft-vocab", vocab])  # no --mtp: no MTP layer is loaded beside it
        # the server's drafting step adds --draft dflash2 --draft-model PACK --draft-fallback none --draft-tap block-input from these keys
        self.assertEqual((config_["drafting"], config_["dflash2"]),
                         ("dflash2", {"pack": self.pack, "family": "qwen4", "tap": "block-input"}))
        self.assertEqual(config_["user_args"], ["--spec", "8", "--draft-conf", "0.5", "--mtp-draft-vocab", vocab])  # what it leaves as given
        self.assertEqual(config_["env"], {"GPU_PINNED_MIN_XFER_SIZE": "1048576", "STRATA_ENGINE_NICE": "0", "STRATA_ROUTE_WIN": "1", "STRATA_DF2_HEAD": "native"})
        self.assertEqual(config_["arch"], "qwen4exp_q4_lite")

    def test_with_the_resident_mode_the_swaps_are_capped(self):
        config_ = self.run_config({**RESIDENT, "drafter": "dflash2", "spec": 6})
        args = config_["args"]
        self.assertEqual(args[args.index("--resident-experts"):], ["--resident-experts", "--adapt-async", "1", "--conversation-cache-mib", "2048",
                                                                  "--adapt-swaps", "24"])
        self.assertEqual((args[args.index("--spec") + 1], config_["user_args"][1]), ("6", "6"))  # one window in the argv and in what is kept
        self.assertEqual(config_["env"]["STRATA_PLE_ANON_RAM"], "1")
        self.assertEqual(config_["env"]["STRATA_DF2_HEAD"], "native")
        mtp = self.run_config({**RESIDENT, "drafter": "mtp"})["args"]
        self.assertEqual(mtp[mtp.index("--resident-experts"):][-2:], ["--adapt-swaps", "24"])  # the same cap with either drafter
        self.assertIn("--mtp", mtp)
        self.assertEqual(self.run_config({**RESIDENT, "drafter": "mtp"}), self.run_config(RESIDENT))

    def test_a_window_in_the_configs_extra_args_is_the_one_the_engine_takes(self):
        """The engine takes the last of a repeated option and the server puts `user_args` last over every argument of the same flag: the
        window kept there is the last one of `args`, which is the person's `--spec` when `extra_args` has one."""
        adapter = helpers.q4_adapter(self.dir, models_dir=self.models, extra_args=["--spec", "6"])
        config_ = self.run_config({"drafter": "dflash2"}, adapter)
        args = config_["args"]
        self.assertEqual([args[index + 1] for index, arg in enumerate(args) if arg == "--spec"], ["8", "6"])
        self.assertEqual(config_["user_args"][:2], ["--spec", "6"])
        self.assertEqual(q4.last_value(["--spec", "8", "--x", "--spec", "6"], "--spec"), "6")

    def test_a_confidence_in_the_configs_extra_args_is_the_one_the_server_keeps(self):
        """`user_args` go last over every argument of the same flag, so a `--draft-conf` of `extra_args` (an overgear arm's) must be the
        one kept there; without one, the launcher's 0.5."""
        adapter = helpers.q4_adapter(self.dir, models_dir=self.models, extra_args=["--draft-conf", "0.4"])
        config_ = self.run_config({"drafter": "dflash2"}, adapter)
        self.assertEqual(config_["args"][-2:], ["--draft-conf", "0.4"])
        self.assertEqual(config_["user_args"][2:4], ["--draft-conf", "0.4"])
        self.assertEqual(self.run_config({"drafter": "dflash2"})["user_args"][2:4], ["--draft-conf", "0.5"])

    def test_the_variables_of_the_drafter_and_the_resident_mode_are_recorded_with_the_launch(self):
        spec = self.adapter.build_launch(self.model, {**RESIDENT, "drafter": "dflash2"}, 18200)
        self.assertEqual(spec.env_set, {"STRATA_PLE_ANON_RAM": "1", "STRATA_DF2_HEAD": "native"})
        adapter = helpers.q4_adapter(self.dir, models_dir=self.models, env={"STRATA_DF2_HEAD": None, "STRATA_X": "1"})
        self.assertEqual(adapter.build_launch(self.model, {"drafter": "dflash2"}, 18200).env_set, {"STRATA_DF2_HEAD": None, "STRATA_X": "1"})
        self.assertEqual(self.adapter.build_launch(self.model, {}, 18200).env_set, {})

    def test_the_window_is_the_configs(self):
        adapter = helpers.q4_adapter(self.dir, models_dir=self.models, spec=6, dflash2_spec=10)
        mtp, code = self.run_config({}, adapter)["args"], self.run_config({"drafter": "dflash2"}, adapter)["args"]
        self.assertEqual((mtp[mtp.index("--spec") + 1], code[code.index("--spec") + 1]), ("6", "10"))

    def test_a_drafter_without_its_pack_is_not_started(self):
        os.remove(self.pack)
        with self.assertRaisesRegex(FileNotFoundError, r"strata/dflash2\.pack is missing: no DFlash2 checkpoint fits this model"):
            self.adapter.build_launch(self.model, {"drafter": "dflash2"}, 18200)
        fixtures.dflash2_checkpoint(os.path.join(self.models, "RadixArk"))
        with self.assertRaisesRegex(FileNotFoundError, r"strata/dflash2\.pack is missing: run scripts/strata-q4-prep.sh "):
            self.adapter.build_launch(self.model, {"drafter": "dflash2"}, 18200)
        self.run_config({})  # the MTP start does not need it

    def test_the_pack_is_checked_against_its_checkpoint(self):
        descriptor = self.model["descriptor"]
        self.assertEqual(self.adapter.dflash2_pack(descriptor), (self.pack, None))  # a checkpoint that is gone does not unmake the pack
        self.assertIsNone(q4.dflash2_problem(descriptor, self.models))
        checkpoint = fixtures.dflash2_checkpoint(os.path.join(self.models, "RadixArk"))
        old = os.path.getmtime(checkpoint) + 100
        os.utime(self.pack, (old - 200, old - 200))
        os.utime(checkpoint, (old, old))
        problem = q4.dflash2_problem(descriptor, self.models)
        self.assertIn("older than the checkpoint %s" % os.path.join(self.models, "RadixArk"), problem)
        self.assertIn("run scripts/strata-q4-prep.sh %s" % descriptor["path"], problem)
        self.assertEqual(self.adapter.dflash2_pack(descriptor), (None, problem))
        os.utime(self.pack, (old + 1, old + 1))
        self.assertIsNone(q4.dflash2_problem(descriptor, self.models))
        with open(self.pack, "wb"):
            pass  # an empty file is no pack
        self.assertIn("is missing", q4.dflash2_problem(descriptor, self.models))

    def test_the_pack_is_not_one_of_the_files_every_start_needs(self):
        os.remove(self.pack)
        self.assertIsNone(self.adapter.preparation(self.model["descriptor"]))


class PageCacheTest(Case):
    def files(self, count=3):
        paths = []
        for index in range(count):
            paths.append(os.path.join(self.dir, "f%d" % index))
            with open(paths[-1], "wb") as stream:
                stream.write(b"x" * 4096)
        return paths

    def test_posix_fadvise_dontneed_on_each_file_once(self):
        paths = self.files()
        os.symlink(paths[0], os.path.join(self.dir, "link"))
        calls = []

        def advise(descriptor, offset, length, advice):
            calls.append((os.readlink("/proc/self/fd/%d" % descriptor), offset, length, advice))

        with mock.patch.object(os, "posix_fadvise", advise):
            advised = base.drop_page_cache([*paths, os.path.join(self.dir, "link"), os.path.join(self.dir, "missing")])
        self.assertEqual(advised, 3)  # the link leads to a file already advised, and a missing file is skipped
        self.assertEqual(sorted(calls), sorted((os.path.realpath(path), 0, 0, os.POSIX_FADV_DONTNEED) for path in paths))

    def test_a_file_that_refuses_is_skipped(self):
        paths = self.files(2)

        def advise(descriptor, offset, length, advice):
            if os.readlink("/proc/self/fd/%d" % descriptor) == os.path.realpath(paths[0]):
                raise OSError(22, "invalid")

        with mock.patch.object(os, "posix_fadvise", advise):
            self.assertEqual(base.drop_page_cache(paths), 1)

    def test_it_works_on_real_files(self):
        self.assertEqual(base.drop_page_cache(self.files()), 3)
        self.assertEqual(base.drop_page_cache([]), 0)

    def test_the_supervisor_drops_it_before_the_process_starts(self):
        adapter, order = helpers.q4_adapter(self.dir, "--fake-chunk-delay-s", "0.01"), []
        model = helpers.q4_model(self.dir)
        run = supervisor.Supervisor(os.path.join(self.dir, "state"), helpers.patient(20), 2, 0.05)
        self.addCleanup(run.shutdown)
        real = subprocess.Popen

        def popen(*args, **kwargs):
            order.append("popen")
            return real(*args, **kwargs)

        def drop(paths):
            order.append(("drop", list(paths)))
            return len(paths)

        with mock.patch.object(supervisor, "drop_page_cache", drop), mock.patch.object(subprocess, "Popen", popen):
            run.start(adapter, model, RESIDENT)
            self.assertTrue(run.wait_for(("ready",), helpers.patient(20)), run.status())
        self.assertEqual([entry[0] if isinstance(entry, tuple) else entry for entry in order[:2]], ["drop", "popen"])  # the guard's samples may drop on (MemFree of the machine)
        self.assertEqual(order[0][1], q4.page_cache_files(model["descriptor"]))
        self.assertTrue(any("page cache of %d files dropped" % len(order[0][1]) in line for line in run.logs()), run.logs())
        order.clear()
        run.stop(wait=True)
        with mock.patch.object(supervisor, "drop_page_cache", drop):
            run.start(adapter, model, {})  # a model whose experts all fit asks for nothing
            self.assertTrue(run.wait_for(("ready",), helpers.patient(20)), run.status())
        self.assertEqual(order, [])
        self.assertFalse(any("page cache" in line for line in run.logs()))


    def test_a_resident_start_drops_the_files_it_is_given_beside_its_own_in_one_call_and_another_start_none(self):
        adapter = helpers.q4_adapter(self.dir, "--fake-chunk-delay-s", "0.01")
        model, others, calls = helpers.q4_model(self.dir), self.files(2), []
        run = supervisor.Supervisor(os.path.join(self.dir, "state"), helpers.patient(20), 2, 0.05)
        self.addCleanup(run.shutdown)

        def drop(paths):
            calls.append(list(paths))
            return len(paths)

        own = q4.page_cache_files(model["descriptor"])
        with mock.patch.object(supervisor, "drop_page_cache", drop):
            run.start(adapter, model, RESIDENT, also_drop=lambda: others)
            self.assertTrue(run.wait_for(("ready",), helpers.patient(20)), run.status())
            self.assertEqual(calls[0], [*own, *others])  # one call before the start
            self.assertTrue(all(call == own for call in calls[1:]), calls)  # the guard's samples drop the engine's own files only
            self.assertIn("=== page cache of %d files dropped before the start" % (len(own) + 2), run.logs())
            run.stop(wait=True)
            calls.clear()
            asked = []
            run.start(adapter, model, {}, also_drop=lambda: asked.append(1) or others)  # the start that holds no such memory asks for nothing: the files are not even listed
            self.assertTrue(run.wait_for(("ready",), helpers.patient(20)), run.status())
            self.assertEqual((calls, asked), ([], []))
        self.assertFalse(any("page cache" in line for line in run.logs()))


class FakeMemory:
    """hardware.memory() as a script: the first call is the supervisor's reading at the start, the next ones are the guard's samples; the
    last reading repeats. A reading is (MemAvailable, swap in use) and may go on with MemFree, Cached and AnonPages, all in MiB."""

    def __init__(self, *readings):
        self.readings, self.calls = list(readings), 0

    def __call__(self, *args, **kwargs):
        reading = self.readings[min(self.calls, len(self.readings) - 1)]
        self.calls += 1
        free, cached, anon = (list(reading[2:]) + [None, None, None])[:3]
        return {"ram_available_mib": reading[0], "swap_used_mib": reading[1], "ram_free_mib": free, "ram_cached_mib": cached,
                "ram_anon_mib": anon}


class MemoryGuardTest(Case):
    """A resident start swaps the machine's memory when it bursts: the supervisor stops it, while it is `starting`, and says why."""

    def setUp(self):
        super().setUp()
        self.model = helpers.q4_model(self.dir)
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "30")
        self.run = supervisor.Supervisor(os.path.join(self.dir, "state"), helpers.patient(60), 2, 0.05)
        self.addCleanup(self.run.shutdown)
        patch = mock.patch.object(q4, "GUARD_INTERVAL_S", 0.05)
        patch.start()
        self.addCleanup(patch.stop)

    def start(self, memory, options=RESIDENT):
        """Starts with `memory` as the machine's readings, which stay so until the test ends; True when it got to ready or failed."""
        patch = mock.patch.object(supervisor.hardware, "memory", memory)
        patch.start()
        self.addCleanup(patch.stop)
        self.run.start(self.adapter, self.model, options)
        return self.run.wait_for(("ready", "failed"), helpers.patient(20))

    def test_a_swap_burst_stops_the_start_and_says_how_much(self):
        memory = FakeMemory((50000, 3000), (30000, 3100), (9000, 3000 + 3000, 310, 12000))  # +3000 MiB over the 2048 the guard allows
        patch = mock.patch.object(supervisor.hardware, "memory", memory)
        patch.start()
        self.addCleanup(patch.stop)
        pid = self.run.start(self.adapter, self.model, RESIDENT)["pid"]
        self.assertTrue(self.run.wait_for(("failed",), helpers.patient(20)), self.run.status())
        status = self.run.status()
        self.assertIn("stopped by the memory guard: the swap in use grew by 3000 MiB since the start "
                      "(limit 2048 MiB, MemAvailable 9000 MiB, MemFree 310 MiB, Cached 12000 MiB)", status["error"])
        self.assertIsNone(self.run.ready_port())
        self.assertFalse(helpers.alive(pid), "the engine's process group is stopped")
        self.assertIn("=== " + status["error"].splitlines()[0], self.run.logs())  # the log line is the same sentence

    def test_available_memory_under_the_floor_stops_the_start(self):
        self.assertTrue(self.start(FakeMemory((50000, 3000), (2000, 3000, 150, 9000))))
        status = self.run.status()
        self.assertEqual(status["state"], "failed")
        self.assertIn("MemAvailable fell to 2000 MiB (MemFree 150 MiB, Cached 9000 MiB), under the 2560 MiB", status["error"])

    def test_a_reading_the_system_gives_in_part_is_said_so(self):
        self.assertTrue(self.start(FakeMemory((50000, 3000), (2000, 3000))))  # no MemFree, no Cached
        self.assertIn("MemAvailable fell to 2000 MiB (MemFree unknown, Cached unknown), under", self.run.status()["error"])

    def test_the_floor_and_the_growth_are_limits_not_triggers(self):
        memory = FakeMemory((50000, 3000), (2560, 3000 + 2048))  # exactly at both: the machine is not past them
        patch = mock.patch.object(supervisor.hardware, "memory", memory)
        patch.start()
        self.addCleanup(patch.stop)
        self.run.start(self.adapter, self.model, RESIDENT)
        self.assertTrue(helpers.wait_until(lambda: memory.calls >= 5))  # sampled again and again, and nothing stopped it
        self.assertEqual(self.run.status()["state"], "starting", self.run.status())
        self.run.stop(wait=True)

    def test_a_healthy_start_is_left_alone_and_watched_only_until_it_is_ready(self):
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "0.5")
        memory = FakeMemory((56000, 3140), (30000, 3300), (10400, 3455))  # what the launcher's starts did: +315 MiB at most
        self.assertTrue(self.start(memory))
        self.assertEqual(self.run.status()["state"], "ready", self.run.status())
        calls = memory.calls
        self.assertGreaterEqual(calls, 2)  # the start's reading and at least one sample
        time.sleep(0.4)
        self.assertEqual(memory.calls, calls, "a ready engine is not sampled: the memory is the person's to use")

    def test_a_reading_the_system_does_not_give_is_no_problem(self):
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "0.5")
        self.assertTrue(self.start(FakeMemory((None, None))))
        self.assertEqual(self.run.status()["state"], "ready", self.run.status())

    def test_a_start_that_holds_no_such_memory_is_not_sampled(self):
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "0.5")
        memory = FakeMemory((100, 0), (100, 99999))  # would stop any start that was watched
        self.assertTrue(self.start(memory, {}))
        self.assertEqual((self.run.status()["state"], memory.calls), ("ready", 1))  # the start's own reading, for its log line, and no sample

    def test_every_start_logs_the_memory_it_began_with_after_the_drop_and_before_the_start(self):
        """The 2026-12-06 bursts left no record of the memory at the start: now every start writes it, resident or not."""
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "0.2")
        for options, drops in ((RESIDENT, True), ({}, False)):
            self.run.stop(wait=True)
            self.assertTrue(self.start(FakeMemory((9465, 2170, 310, 12288, 41000)), options))
            lines = [line for line in self.run.logs() if line.startswith("=== ")]
            line = "=== memory before the start: MemFree 310 MiB, MemAvailable 9465 MiB, Cached 12288 MiB, AnonPages 41000 MiB, swap in use 2170 MiB"
            self.assertIn(line, lines)
            where = lines.index(line)
            self.assertTrue(lines[where + 1].startswith("=== ") and " start: " in lines[where + 1], lines)
            self.assertEqual(any("page cache of" in earlier for earlier in lines[:where]), drops, lines)
            if drops:
                self.assertIn("files dropped before the start", lines[where - 1])

    def drops(self):
        """Records every call of the supervisor's page cache drop: the one before the start, then the guard's samples (each checked to leave
        the supervisor's lock alone: a thread that asks for the status gets it while the drop runs)."""
        calls, answered = [], []

        def drop(paths):
            calls.append(list(paths))
            if len(calls) > 1:
                asker = threading.Thread(target=self.run.status)
                asker.start()
                asker.join(2.0)
                answered.append(not asker.is_alive())
            return len(paths)

        patch = mock.patch.object(supervisor, "drop_page_cache", drop)
        patch.start()
        self.addCleanup(patch.stop)
        return calls, answered

    def test_a_resident_start_drops_its_own_files_at_each_sample_under_the_threshold_and_stops_at_ready(self):
        """2026-12-06 07:42: the engine's own reads refilled the cache to 8 GiB, MemFree fell to 300 MiB and the kernel swapped the engine's
        memory instead of giving the cache back. A guard sample that finds MemFree under 4096 MiB drops the cache of the engine's files, each one
        of them, and the ready line counts the samples that dropped."""
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "0.6")
        calls, answered = self.drops()
        memory = FakeMemory((50000, 3000, 48000, 1000, 900), (30000, 3400, 3000, 9000, 20000), (12000, 3900, 500, 9500, 30000),
                            (12000, 4000, 1500, 9000, 31000))  # the last reading repeats: every sample from the second on is under 4096 MiB, and so is the one at ready
        self.assertTrue(self.start(memory))
        self.assertEqual(self.run.status()["state"], "ready", self.run.status())
        own = q4.page_cache_files(self.model["descriptor"])
        samples = memory.calls - 2  # the start's reading and the one at ready are not samples
        self.assertGreaterEqual(samples, 3)
        self.assertEqual(calls, [own] * (samples + 1))  # the first call is the drop before the start; then the engine's own files at each sample, and no other model's
        self.assertEqual(answered, [True] * samples, "GET /api/status must not wait for a drop")
        ready = [line for line in self.run.logs() if line.startswith("=== memory at ")]
        self.assertEqual(ready, ["=== memory at ready: MemFree 1500 MiB, MemAvailable 12000 MiB, Cached 9000 MiB, AnonPages 31000 MiB, swap in use 4000 MiB; "
                                 "while starting: swap grew 1000 MiB, MemFree fell to 500 MiB; page cache of %d files dropped %d times" % (len(own), samples)])
        before = len(calls)
        time.sleep(0.4)
        self.assertEqual(len(calls), before, "a ready engine's cache is left alone")
        self.assertEqual(memory.calls, samples + 2)
        self.assertEqual(len([line for line in self.run.logs() if "page cache of" in line and "dropped" in line]), 2)  # before the start, at ready: not one per sample

    def test_no_sample_drops_while_memfree_stays_at_or_above_the_threshold(self):
        """Above it the kernel does not reclaim and a drop only makes the engine read its files again: the 2026-12-06 starts that dropped at every
        sample took 219 and 232 s against 146 to 150 s. The ready line says so: 0 drops."""
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "0.6")
        calls, _ = self.drops()
        memory = FakeMemory((50000, 3000, 48000, 1000, 900), (30000, 3000, 20000, 9000, 20000), (12000, 3000, 4096, 9500, 30000))  # 4096 repeats: the threshold itself
        self.assertTrue(self.start(memory))
        self.assertEqual(self.run.status()["state"], "ready", self.run.status())
        self.assertGreaterEqual(memory.calls, 5)  # sampled again and again
        self.assertEqual(calls, [q4.page_cache_files(self.model["descriptor"])], "only the drop before the start")
        ready = [line for line in self.run.logs() if line.startswith("=== memory at ")]
        self.assertEqual(ready, ["=== memory at ready: MemFree 4096 MiB, MemAvailable 12000 MiB, Cached 9500 MiB, AnonPages 30000 MiB, swap in use 3000 MiB; "
                                 "while starting: swap grew 0 MiB, MemFree fell to 4096 MiB; page cache of its files dropped 0 times"])

    def test_the_sample_one_mib_under_the_threshold_drops_and_the_one_at_it_does_not(self):
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "1.5")
        calls, _ = self.drops()
        memory = FakeMemory((50000, 3000, 48000), (30000, 3000, 4097), (30000, 3000, 4096), (30000, 3000, 4095), (30000, 3000, 4096), (30000, 3000, 5000))
        self.assertTrue(self.start(memory))
        self.assertEqual(self.run.status()["state"], "ready", self.run.status())
        self.assertGreaterEqual(memory.calls, 8)  # the whole script was read, and the last reading (5000) repeated
        self.assertEqual(len(calls), 2, "the drop before the start and the one sample at 4095 MiB")
        self.assertIn("MemFree fell to 4095 MiB; page cache of %d files dropped 1 times" % len(calls[0]), [line for line in self.run.logs() if "at ready" in line][0])

    def test_a_sample_whose_memfree_is_unknown_never_drops(self):
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "0.5")
        calls, _ = self.drops()
        self.assertTrue(self.start(FakeMemory((50000, 3000), (30000, 3000))))  # no MemFree at all
        self.assertEqual(len(calls), 1)
        self.assertIn("MemFree fell to unknown; page cache of its files dropped 0 times", [line for line in self.run.logs() if "at ready" in line][0])

    def test_which_samples_drop(self):
        record = supervisor.StartRecord(None, None, ["a.gguf"])
        for free, drops in ((100, True), (4095, True), (4096, False), (4097, False), (60000, False), (0, True), (None, False)):
            self.assertEqual(record.wants_drop({"ram_free_mib": free}), drops, free)
        self.assertFalse(record.wants_drop({}))
        self.assertFalse(supervisor.StartRecord(None, None, []).wants_drop({"ram_free_mib": 100}), "a start with no files drops nothing")

    def test_the_ready_line_comes_before_the_ready_state(self):
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "0.2")
        self.drops()
        seen = []
        real = self.run._set_state

        def set_state(state):
            if state == "ready":
                seen.append(any(line.startswith("=== memory at ready: ") for line in self.run.logs()))
            real(state)

        with mock.patch.object(self.run, "_set_state", set_state):
            self.assertTrue(self.start(FakeMemory((50000, 3000, 48000, 1000, 900))))
        self.assertEqual(seen, [True])

    def test_a_start_that_is_not_resident_never_drops_nor_writes_the_ready_line(self):
        self.adapter = helpers.q4_adapter(self.dir, "--fake-load-s", "0.5")
        calls, _ = self.drops()
        memory = FakeMemory((50000, 3000, 100, 1000, 900))  # a MemFree that would make any sample of a watched start drop
        self.assertTrue(self.start(memory, {}))
        time.sleep(0.2)
        self.assertEqual((self.run.status()["state"], calls, memory.calls), ("ready", [], 1))
        self.assertFalse(any(line.startswith("=== memory at ") or "page cache" in line for line in self.run.logs()), self.run.logs())

    def test_the_guard_stop_line_carries_the_figures_of_the_start(self):
        """The line after the reason: the memory at the stop, how far the swap grew, the lowest MemFree of the start (a sample before the stop
        had it lower than the stop's), and the drops made until then."""
        calls, _ = self.drops()
        memory = FakeMemory((50000, 3000, 48000, 1000, 900), (30000, 3100, 200, 9000, 20000), (9000, 6000, 310, 12000, 41000))
        self.assertTrue(self.start(memory))
        self.assertEqual(self.run.status()["state"], "failed", self.run.status())
        lines = [line for line in self.run.logs() if line.startswith("=== ")]
        where = next(index for index, line in enumerate(lines) if line.startswith("=== stopped by the memory guard"))
        self.assertEqual(lines[where + 1], "=== memory at the guard's stop: MemFree 310 MiB, MemAvailable 9000 MiB, Cached 12000 MiB, AnonPages 41000 MiB, "
                                           "swap in use 6000 MiB; while starting: swap grew 3000 MiB, MemFree fell to 200 MiB; "
                                           "page cache of %d files dropped 1 times" % len(calls[0]))
        self.assertEqual(len(calls), 2)  # before the start and after the one healthy sample: the stopping sample drops nothing
        self.assertFalse(any(line.startswith("=== memory at ready") for line in lines))
        time.sleep(0.3)
        self.assertEqual(len(calls), 2, "nothing is dropped once the guard has stopped the start")

    def test_the_guard_stop_line_says_no_drops_when_the_first_sample_stops_it(self):
        """The stopping sample drops nothing even under the threshold, and the count then reads 0."""
        calls, _ = self.drops()
        self.assertTrue(self.start(FakeMemory((50000, 3000, 48000, 1000, 900), (9000, 6000, 310, 12000, 41000))))
        self.assertEqual(self.run.status()["state"], "failed", self.run.status())
        lines = [line for line in self.run.logs() if line.startswith("=== memory at the guard's stop")]
        self.assertEqual(lines, ["=== memory at the guard's stop: MemFree 310 MiB, MemAvailable 9000 MiB, Cached 12000 MiB, AnonPages 41000 MiB, "
                                 "swap in use 6000 MiB; while starting: swap grew 3000 MiB, MemFree fell to 310 MiB; page cache of its files dropped 0 times"])
        self.assertEqual(len(calls), 1, "only the drop before the start")

    def test_the_figures_the_system_does_not_give_are_unknown(self):
        record = supervisor.StartRecord(None, None, [])
        self.assertEqual(record.line("ready", {}), "=== memory at ready: " + supervisor.memory_line({}) + "; while starting: swap grew unknown, "
                                                   "MemFree fell to unknown")  # and no drop clause: the start drops nothing
        self.assertEqual(supervisor.StartRecord(None, None, ["a.gguf"]).line("ready", {}), "=== memory at ready: " + supervisor.memory_line({}) +
                         "; while starting: swap grew unknown, MemFree fell to unknown; page cache of its files dropped 0 times")


class FakeTools:
    """Upstream's tools, as a recorder that writes what each leaves behind. `fail` is a script name, or "mtp_fetch.py verify" for one of
    mtp_fetch.py's commands."""

    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def __call__(self, argv, log=None):
        script = os.path.basename(argv[2])
        self.calls.append(argv[2:])
        arguments = argv[3:]
        if self.fail and self.fail in (script, "%s %s" % (script, arguments[0] if arguments else "")):
            raise strata_q4_prep.PrepareError("%s exited with code 2: boom" % script)
        option = lambda flag: arguments[arguments.index(flag) + 1]  # noqa: E731
        if script == "qwen4_split_gguf.py":
            with open(option("--out"), "wb") as stream:
                stream.write(b"GGUF trunk")
        elif script == "iq_pack.py":
            assert os.path.isfile(option("--gguf")), "the pack is made from the finished trunk"
            fixtures.make_pack(option("--out"), experts=256)
        elif script == "mtp_fetch.py" and arguments[0] == "fetch":
            os.makedirs(option("--out"), exist_ok=True)  # one raw file per tensor and the manifest, resumable: what is there stays
            for name in ("mtp-manifest.json", "mtp.fc_embedding.weight.bin"):
                open(os.path.join(option("--out"), name), "wb").close()
        elif script == "mtp_fetch.py":
            assert arguments[0] == "verify" and os.path.isfile(os.path.join(option("--out"), "mtp-manifest.json")), "what was fetched is checked"
        elif script == "mtp_pack.py":
            assert os.path.isfile(os.path.join(option("--src"), "mtp-manifest.json")), "the packing reads what was fetched"
            with open(option("--out"), "wb") as stream:
                stream.write(b"GGUF mtp")
        elif script == "mtp_rt.py":
            assert os.path.isfile(option("--gguf")), "the runtime is made from the packed layer"
            os.makedirs(option("--out"), exist_ok=True)
            for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt"):  # the tool's own files: no source.txt, no draft vocabulary
                with open(os.path.join(option("--out"), name), "wb") as stream:
                    stream.write(b"1207")
        elif script == "qwen4_neutral_profile.py":
            with open(arguments[0], "wb") as stream:
                stream.write(b"STRP")
        elif script == "dflash2_pack.py":
            assert os.path.isfile(arguments[0]) and os.path.isfile(arguments[1]), "the pack is made from the checkpoint's two files"
            with open(arguments[2], "wb") as stream:
                stream.write(b"DF2P")


class PrepareTest(Case):
    def setUp(self):
        super().setUp()
        self.root = os.path.join(self.dir, "checkout")
        os.makedirs(os.path.join(self.root, "terminal", "tools"))
        for name in strata_q4_prep.TOOLS:
            with open(os.path.join(self.root, "terminal", "tools", name), "w") as stream:
                stream.write('QWEN4_REVISION = "%s"\n' % q4.MTP_REVISION if name == "mtp_fetch.py" else "")
        self.python = os.path.join(self.dir, "venv-python")
        with open(self.python, "w") as stream:
            stream.write("#!/bin/sh\n")
        os.chmod(self.python, 0o755)
        self.lists = os.path.join(self.dir, "mtp_vocab")
        os.makedirs(self.lists)
        with open(os.path.join(self.lists, "gpt2-qwen4-1000.txt"), "w") as stream:
            stream.write("\n".join(str(i) for i in (5, 9, 4294967295, 7)) + "\n")
        patcher = mock.patch.object(matrix, "MTP_VOCAB_DIR", self.lists)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.models = os.path.join(self.dir, "models")
        os.makedirs(self.models)
        self.descriptor = classify.classify(fixtures.qwen4_gguf(self.models))
        self.paths = q4.prepared_paths(self.descriptor)

    def prepare(self, tools=None, **kwargs):
        tools = tools or FakeTools()
        done = strata_q4_prep.Preparation(self.descriptor, self.python, self.root, run=tools, log=lambda line: None, **kwargs).prepare()
        return tools, done

    def test_makes_every_file_with_upstreams_tools(self):
        tools, done = self.prepare()
        self.assertEqual(done, ["trunk40.gguf", "pack/", "pack-resident/", "rt/", "rt/draft_vocab.bin",
                                "expert-profile-40x256.bin"])  # no DFlash2 checkpoint beside it: that step says so and makes nothing
        tool = lambda name: os.path.join(self.root, "terminal", "tools", name)  # noqa: E731
        beside = os.path.join(self.models, "strata")
        url = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/"
        self.assertEqual(tools.calls, [
            [tool("qwen4_split_gguf.py"), "--gguf", self.descriptor["path"], "--out", beside + "/trunk40.gguf.part"],
            [tool("iq_pack.py"), "--gguf", beside + "/trunk40.gguf", "--out", beside + "/pack", "--compat-bf16"],
            # the MTP layer, from Qwen's pinned weights and not from the model's blk.40: fetch, check, pack, runtime, in that order
            [tool("mtp_fetch.py"), "fetch", "--out", beside + "/mtp-bf16", "--repo", url],
            [tool("mtp_fetch.py"), "verify", "--out", beside + "/mtp-bf16", "--repo", url],
            [tool("mtp_pack.py"), "--src", beside + "/mtp-bf16", "--experts", "q8_0", "--out", beside + "/mtp-bf16/mtp-q8_0.gguf"],
            [tool("mtp_rt.py"), "--gguf", beside + "/mtp-bf16/mtp-q8_0.gguf", "--out", beside + "/rt.part"],
            [tool("qwen4_neutral_profile.py"), beside + "/expert-profile-40x256.bin.part"]])
        self.assertEqual(sorted(os.listdir(beside)), ["expert-profile-40x256.bin", "pack", "pack-resident", "rt", "trunk40.gguf"])  # no .part, no work directory
        self.assertEqual(sorted(os.listdir(beside + "/rt")), ["dense.bin", "dense.txt", "draft_vocab.bin", "experts.bin", "experts.txt", "source.txt"])
        with open(beside + "/rt/source.txt") as stream:  # which weights the layer is made from
            self.assertEqual(stream.read(), "Qwen/Qwen4-35B-A3B@e45bb9529f2e6c3f4c2c91984926a3e1619f296d\n")
        # the draft vocabulary: firemine's list for the tokenizer, raw little-endian uint32 ids
        with open(os.path.join(beside, "rt", "draft_vocab.bin"), "rb") as stream:
            self.assertEqual(stream.read(), struct.pack("<4I", 5, 9, 4294967295, 7))
        self.assertIsNone(helpers.q4_adapter(self.dir).preparation(self.descriptor))  # what the launcher looks at is all there

    def test_a_second_run_does_nothing(self):
        self.prepare()
        tools, done = self.prepare()
        self.assertEqual((done, tools.calls), ([], []))

    def test_what_a_stopped_run_left_is_made_again(self):
        os.makedirs(self.paths["rt"])
        os.makedirs(self.paths["pack"])
        for path, text in ((self.paths["trunk"], b""), (self.paths["trunk"] + ".part", b"half"),
                           (os.path.join(self.paths["rt"], "dense.bin"), b"half"),  # no experts.txt: the tool writes it last
                           (os.path.join(self.paths["pack"], "index.txt"), b"half")):  # no native_experts.txt: published last
            with open(path, "wb") as stream:
                stream.write(text)
        tools, done = self.prepare()
        self.assertEqual(done, ["trunk40.gguf", "pack/", "pack-resident/", "rt/", "rt/draft_vocab.bin", "expert-profile-40x256.bin"])
        self.assertEqual(len(tools.calls), 7)
        self.assertFalse(os.path.exists(self.paths["trunk"] + ".part"))
        with open(os.path.join(self.paths["pack"], "index.txt")) as stream:
            self.assertTrue(stream.read().startswith("# strata pack index"))  # the old pack was cleared first

    def test_a_new_trunk_makes_the_pack_stale(self):
        self.prepare()
        os.utime(self.paths["pack"] + "/native_experts.txt", (1, 1))  # the pack is older than its trunk: offsets into another cut
        tools, done = self.prepare()
        self.assertEqual(done, ["pack/"])  # the links, by name, still lead to the files of the pack that was emptied and made again
        self.assertEqual([os.path.basename(call[0]) for call in tools.calls], ["iq_pack.py"])
        os.remove(self.paths["trunk"])  # a trunk made again: so is the pack, whose offsets point into it
        tools, done = self.prepare()
        self.assertEqual(done, ["trunk40.gguf", "pack/"])

    def stale(self, trunk: bool, rt: bool):
        """A shard replaced after the files were made: the shards 100 s old, the trunk and the MTP layer's files (when asked) 200 s old."""
        now = time.time()
        for path in self.descriptor["files"]:
            os.utime(path, (now - 100, now - 100))
        if trunk:
            os.utime(self.paths["trunk"], (now - 200, now - 200))
        if rt:
            for name in os.listdir(self.paths["rt"]):
                os.utime(os.path.join(self.paths["rt"], name), (now - 200, now - 200))

    def test_a_trunk_older_than_the_model_is_made_again_without_force(self):
        """What the launcher's `not prepared ... older than the model's files: run scripts/strata-q4-prep.sh` asks for must work."""
        self.prepare()
        self.stale(trunk=True, rt=True)
        adapter = helpers.q4_adapter(self.dir)
        self.assertIn("trunk40.gguf is older than the model's files", adapter.preparation(self.descriptor))
        tools, done = self.prepare()  # no force
        self.assertEqual(done, ["trunk40.gguf", "pack/"])  # the pack follows its trunk; the MTP layer is not cut from the shards, the profile and vocabulary stay
        self.assertEqual([os.path.basename(call[0]) for call in tools.calls], ["qwen4_split_gguf.py", "iq_pack.py"])
        self.assertIsNone(adapter.preparation(self.descriptor))
        tools, done = self.prepare()
        self.assertEqual((done, tools.calls), ([], []))  # and it is finished: the next run does nothing

    def test_an_mtp_layer_of_another_source_is_made_again_alone(self):
        self.prepare()
        source = os.path.join(self.paths["rt"], "source.txt")
        adapter = helpers.q4_adapter(self.dir)
        for text in (None, "Qwen/Qwen4-35B-A3B@0123456789abcdef0123456789abcdef01234567\n", "Qwen/Qwen4-35B-A3B@e45bb9529f2e6c3f4c2c91984926a3e1619f296d"):
            if text is None:  # what the earlier preparation (the layer cut from blk.40) left: no source.txt
                os.remove(source)
            else:
                with open(source, "w") as stream:
                    stream.write(text)
            for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt"):
                with open(os.path.join(self.paths["rt"], name), "wb") as stream:
                    stream.write(b"blk.40")
            self.assertIn("rt/ is not the MTP layer of Qwen's pinned revision", adapter.preparation(self.descriptor), repr(text))
            tools, done = self.prepare()
            self.assertEqual(done, ["rt/", "rt/draft_vocab.bin"], repr(text))  # the old directory went whole, the draft vocabulary is written again
            self.assertEqual([os.path.basename(call[0]) + (" " + call[1] if call[0].endswith("mtp_fetch.py") else "") for call in tools.calls],
                             ["mtp_fetch.py fetch", "mtp_fetch.py verify", "mtp_pack.py", "mtp_rt.py"], repr(text))
            with open(os.path.join(self.paths["rt"], "dense.bin"), "rb") as stream:
                self.assertEqual(stream.read(), b"1207")  # the new layer, not the one of blk.40
            self.assertIsNone(adapter.preparation(self.descriptor))
            tools, done = self.prepare()
            self.assertEqual((done, tools.calls), ([], []))

    def test_an_mtp_layer_of_the_pinned_source_is_up_to_date_whatever_the_shards_age(self):
        self.prepare()
        self.stale(trunk=False, rt=True)  # the shards are newer than every file of rt/, the trunk is newer than the shards
        adapter = helpers.q4_adapter(self.dir)
        self.assertIsNone(adapter.preparation(self.descriptor))
        tools, done = self.prepare()
        self.assertEqual((done, tools.calls), ([], []))

    def test_a_failing_verify_stops_the_layer_and_leaves_the_old_one_in_place(self):
        self.prepare()
        rt = self.paths["rt"]
        with open(os.path.join(rt, "source.txt"), "w") as stream:  # a layer of another source: it is made again
            stream.write("Qwen/Qwen4-35B-A3B@0123456789abcdef0123456789abcdef01234567\n")
        with open(os.path.join(rt, "dense.bin"), "wb") as stream:
            stream.write(b"old")
        before = sorted(os.listdir(rt))
        with self.assertRaisesRegex(strata_q4_prep.PrepareError, "mtp_fetch.py exited with code 2: boom"):
            self.prepare(FakeTools(fail="mtp_fetch.py verify"))
        self.assertEqual(sorted(os.listdir(rt)), before)  # rt/ is as it was, source.txt included: the next run makes the layer again
        with open(os.path.join(rt, "dense.bin"), "rb") as stream:
            self.assertEqual(stream.read(), b"old")
        self.assertFalse(os.path.exists(rt + ".part"))
        self.assertTrue(os.path.isfile(os.path.join(self.paths["mtp_work"], "mtp-manifest.json")))  # what was fetched stays: the next fetch resumes it
        self.assertIn("rt/ is not the MTP layer of Qwen's pinned revision", helpers.q4_adapter(self.dir).preparation(self.descriptor))
        tools, done = self.prepare()
        self.assertEqual(done, ["rt/", "rt/draft_vocab.bin"])  # the directory is replaced whole: the draft vocabulary is written into the new one
        self.assertEqual([call[1] for call in tools.calls if call[0].endswith("mtp_fetch.py")], ["fetch", "verify"])
        self.assertEqual(tools.calls[0][3], self.paths["mtp_work"])  # the same work directory
        self.assertFalse(os.path.exists(self.paths["mtp_work"]))  # removed once the layer is made
        self.assertIsNone(helpers.q4_adapter(self.dir).preparation(self.descriptor))

    def test_every_step_of_the_layer_leaves_the_old_one_in_place_when_it_fails(self):
        self.prepare()
        rt = self.paths["rt"]
        os.remove(os.path.join(rt, "source.txt"))
        with open(os.path.join(rt, "dense.bin"), "wb") as stream:
            stream.write(b"old")

        class Incomplete(FakeTools):  # a runtime tool that ends well and leaves a file out
            def __call__(self, argv, log=None):
                super().__call__(argv, log)
                if os.path.basename(argv[2]) == "mtp_rt.py":
                    os.remove(os.path.join(argv[argv.index("--out") + 1], "experts.txt"))

        for tools, message in ((FakeTools(fail="mtp_fetch.py fetch"), "mtp_fetch.py exited"), (FakeTools(fail="mtp_pack.py"), "mtp_pack.py exited"),
                               (FakeTools(fail="mtp_rt.py"), "mtp_rt.py exited"), (Incomplete(), "mtp_rt.py did not write experts.txt")):
            with self.assertRaisesRegex(strata_q4_prep.PrepareError, message):
                self.prepare(tools)
            self.assertEqual(sorted(os.listdir(rt)), ["dense.bin", "dense.txt", "draft_vocab.bin", "experts.bin", "experts.txt"], message)
            with open(os.path.join(rt, "dense.bin"), "rb") as stream:
                self.assertEqual(stream.read(), b"old", message)

    def test_a_half_made_runtime_is_cleared_before_the_tool_writes_again(self):
        self.prepare()
        os.remove(os.path.join(self.paths["rt"], "source.txt"))
        os.makedirs(self.paths["rt"] + ".part")
        with open(os.path.join(self.paths["rt"] + ".part", "junk.bin"), "wb") as stream:
            stream.write(b"half")
        tools, done = self.prepare()
        self.assertEqual(done, ["rt/", "rt/draft_vocab.bin"])
        self.assertEqual(sorted(os.listdir(self.paths["rt"])), ["dense.bin", "dense.txt", "draft_vocab.bin", "experts.bin", "experts.txt", "source.txt"])
        self.assertFalse(os.path.exists(self.paths["rt"] + ".part"))

    def test_a_fetch_tool_that_pins_another_revision_stops_the_preparation(self):
        # its verify would check nothing for our address: nothing is run, nothing is written
        with open(os.path.join(self.root, "terminal", "tools", "mtp_fetch.py"), "w") as stream:
            stream.write('QWEN4_REVISION = "0000000000000000000000000000000000000000"\n')
        tools = FakeTools()
        with self.assertRaisesRegex(strata_q4_prep.PrepareError, "does not pin the MTP revision %s" % q4.MTP_REVISION):
            self.prepare(tools)
        self.assertEqual(tools.calls, [])

    def test_the_draft_vocabulary_is_checked_by_its_content_not_its_age(self):
        self.prepare()
        os.utime(os.path.join(self.paths["rt"], "draft_vocab.bin"), (1, 1))
        self.stale(trunk=False, rt=False)
        tools, done = self.prepare()
        self.assertEqual((done, tools.calls), ([], []))

    def test_force_makes_everything_again(self):
        self.prepare()
        tools, done = self.prepare(force=True)
        self.assertEqual(len(done), 6)
        self.assertEqual(len(tools.calls), 7)

    def test_force_removes_a_leftover_work_directory(self):
        self.prepare()
        os.makedirs(self.paths["mtp_work"])
        with open(os.path.join(self.paths["mtp_work"], "old-tensor.bin"), "wb") as stream:
            stream.write(b"fetched earlier")
        with self.assertRaisesRegex(strata_q4_prep.PrepareError, "mtp_fetch.py exited"):  # the fetch fails before it writes anything
            self.prepare(FakeTools(fail="mtp_fetch.py fetch"), force=True)
        self.assertFalse(os.path.exists(self.paths["mtp_work"]))
        tools, done = self.prepare(force=True)
        self.assertEqual(len(done), 6)
        self.assertFalse(os.path.exists(self.paths["mtp_work"]))

    def test_a_forced_run_that_fails_leaves_the_files_the_engine_reads(self):
        """`--force` with no network: the MTP layer that was there was deleted before the fetch failed, so a model that ran before was not prepared any more."""
        self.prepare()
        adapter = helpers.q4_adapter(self.dir)
        for fail in ("mtp_fetch.py fetch", "mtp_fetch.py verify", "mtp_rt.py", "qwen4_neutral_profile.py", "qwen4_split_gguf.py"):
            with self.subTest(fail=fail):
                with self.assertRaises(strata_q4_prep.PrepareError):
                    self.prepare(FakeTools(fail=fail), force=True)
                self.assertIsNone(adapter.preparation(self.descriptor))
        tools, done = self.prepare(force=True)
        self.assertEqual((len(done), len(tools.calls)), (6, 7))  # and a run that finds its tools again makes everything

    def test_force_keeps_a_dflash2_pack_whose_checkpoint_is_gone(self):
        """The pack is all the engine reads (`dflash2_problem` asks for no checkpoint), and without the checkpoint nothing can make it again."""
        directory = self.checkpoint()
        self.prepare(models_dir=self.models)
        shutil.rmtree(directory)
        tools, done = self.prepare(models_dir=self.models, force=True)
        self.assertEqual((len(done), "dflash2.pack" in done), (6, False))
        self.assertIsNone(q4.dflash2_problem(self.descriptor, self.models))

    # ---------------------------------------------------------------- pack-resident/ and the DFlash2 pack

    def test_the_resident_pack_is_links_to_the_pack_without_the_engine_written_file(self):
        self.prepare()
        links = self.paths["pack_resident"]
        self.assertEqual(sorted(os.listdir(links)), ["index.txt", "native_experts.txt", "tokenizer"])
        for name in os.listdir(links):  # relative: the model's folder can be moved
            self.assertEqual(os.readlink(os.path.join(links, name)), os.path.join("..", "pack", name))
        experts = os.path.join(self.paths["pack"], "experts.bin")
        with open(experts, "wb") as stream:  # an engine started with STRATA_ARENA_MMAP=1 writes it, 32 GiB, into the pack
            stream.write(b"engine-written")
        tools, done = self.prepare()
        self.assertEqual((done, tools.calls), ([], []))  # it is not part of what is linked, nor a reason to make anything again
        self.assertNotIn("experts.bin", os.listdir(links))
        self.assertEqual(open(experts, "rb").read(), b"engine-written")  # and it is not deleted
        self.assertIsNone(helpers.q4_adapter(self.dir).preparation(self.descriptor))

    def test_the_links_follow_the_pack_without_touching_it(self):
        self.prepare()
        with open(os.path.join(self.paths["pack"], "conversions.json"), "w") as stream:  # a file the pack tool's next version writes
            stream.write("{}")
        before = {name: os.stat(os.path.join(self.paths["pack"], name)).st_ino for name in os.listdir(self.paths["pack"])}
        self.assertIn("pack-resident/ does not match", helpers.q4_adapter(self.dir).preparation(self.descriptor))
        tools, done = self.prepare()
        self.assertEqual((done, tools.calls), (["pack-resident/"], []))  # links only: no tool runs
        self.assertIn("conversions.json", os.listdir(self.paths["pack_resident"]))
        self.assertEqual(before, {name: os.stat(os.path.join(self.paths["pack"], name)).st_ino for name in before})  # the pack itself is as it was
        self.assertTrue(os.path.isfile(os.path.join(self.paths["pack"], "tokenizer", "vocab.json")))
        # a copy where a link belongs is made a link again, and removing it does not follow a link into the pack
        links = self.paths["pack_resident"]
        os.remove(os.path.join(links, "tokenizer"))
        os.makedirs(os.path.join(links, "tokenizer"))
        with open(os.path.join(links, "tokenizer", "vocab.json"), "w") as stream:
            stream.write("{}")
        tools, done = self.prepare()
        self.assertEqual(done, ["pack-resident/"])
        self.assertTrue(os.path.islink(os.path.join(links, "tokenizer")))
        self.assertTrue(os.path.isfile(os.path.join(self.paths["pack"], "tokenizer", "vocab.json")))
        # a link that leads to a deleted file is a dead one
        os.symlink("../pack/gone.txt", os.path.join(links, "gone.txt"))
        tools, done = self.prepare()
        self.assertEqual((done, os.path.lexists(os.path.join(links, "gone.txt"))), (["pack-resident/"], False))

    def test_an_engine_written_experts_bin_is_never_deleted(self):
        """32 GiB beside the Q8's pack that the user keeps: neither a pack made again nor --force removes it."""
        self.prepare()
        experts = os.path.join(self.paths["pack"], "experts.bin")
        with open(experts, "wb") as stream:
            stream.write(b"engine-written")
        logged = []
        run = lambda **kwargs: strata_q4_prep.Preparation(self.descriptor, self.python, self.root, run=FakeTools(), log=logged.append,  # noqa: E731
                                                          **kwargs).prepare()
        os.utime(self.paths["pack"] + "/native_experts.txt", (1, 1))  # the pack is older than its trunk: made again from nothing
        self.assertEqual(run(), ["pack/"])
        self.assertEqual(open(experts, "rb").read(), b"engine-written")
        self.assertEqual(sorted(os.listdir(self.paths["pack"])), ["experts.bin", "index.txt", "native_experts.txt", "tokenizer"])
        self.assertTrue(any(line.startswith("pack/experts.bin") and "kept" in line for line in logged), logged)
        logged.clear()
        self.assertEqual(len(run(force=True)), 6)
        self.assertEqual(open(experts, "rb").read(), b"engine-written")
        self.assertEqual([line for line in logged if "experts.bin" in line and "kept" in line].__len__(), 1)  # said once
        self.assertNotIn("experts.bin", os.listdir(self.paths["pack_resident"]))  # and the resident mode's directory still has no link to it
        self.assertIsNone(q4.resident_pack_problem(self.descriptor))

    def test_force_makes_the_links_again(self):
        self.prepare()
        tools, done = self.prepare(force=True)
        self.assertIn("pack-resident/", done)
        self.assertIsNone(q4.resident_pack_problem(self.descriptor))

    def checkpoint(self, name="Qwen4-35B-A3B-DFlash2-RadixArk"):
        return os.path.dirname(fixtures.dflash2_checkpoint(os.path.join(self.models, name)))

    def test_the_dflash2_pack_is_made_from_the_checkpoint_that_fits(self):
        directory = self.checkpoint()
        self.checkpoint("Other-DFlash2")  # a second one that fits: no choice is made between them, and no pack is made
        logged = []
        done = strata_q4_prep.Preparation(self.descriptor, self.python, self.root, run=FakeTools(), log=logged.append,
                                          models_dir=self.models).prepare()
        self.assertNotIn("dflash2.pack", done)
        self.assertTrue(any(line.startswith("dflash2.pack") and "several DFlash2 drafters fit this model" in line for line in logged), logged)
        self.assertIsNone(helpers.q4_adapter(self.dir).preparation(self.descriptor))  # the MTP engine's files are made and stay
        shutil.rmtree(os.path.join(self.models, "Other-DFlash2"))
        tools, done = self.prepare(models_dir=self.models)
        self.assertEqual(done, ["dflash2.pack"])
        self.assertEqual(tools.calls, [[os.path.join(self.root, "terminal", "tools", "dflash2_pack.py"),
                                        os.path.join(directory, "model.safetensors"), os.path.join(directory, "config.json"),
                                        self.paths["dflash2"] + ".part"]])
        self.assertEqual(open(self.paths["dflash2"], "rb").read(), b"DF2P")
        self.assertFalse(os.path.exists(self.paths["dflash2"] + ".part"))
        tools, done = self.prepare(models_dir=self.models)
        self.assertEqual((done, tools.calls), ([], []))
        self.assertIsNone(q4.dflash2_problem(self.descriptor, self.models))

    def test_the_dflash2_pack_is_made_again_when_its_checkpoint_is_newer(self):
        directory = self.checkpoint()
        self.prepare(models_dir=self.models)
        earlier = os.path.getmtime(os.path.join(directory, "model.safetensors")) - 100  # the checkpoint was replaced after the pack was made
        os.utime(self.paths["dflash2"], (earlier, earlier))
        self.assertIn("older than the checkpoint", q4.dflash2_problem(self.descriptor, self.models))
        tools, done = self.prepare(models_dir=self.models)
        self.assertEqual((done, [os.path.basename(call[0]) for call in tools.calls]), (["dflash2.pack"], ["dflash2_pack.py"]))
        self.assertIsNone(q4.dflash2_problem(self.descriptor, self.models))

    def test_without_a_checkpoint_the_step_says_so_and_nothing_else_changes(self):
        logged = []
        done = strata_q4_prep.Preparation(self.descriptor, self.python, self.root, run=FakeTools(), log=logged.append,
                                          models_dir=self.models).prepare()
        self.assertNotIn("dflash2.pack", done)
        self.assertTrue(any(line.startswith("dflash2.pack") and "skipped (no DFlash2 checkpoint fits this model" in line for line in logged), logged)
        self.assertFalse(os.path.exists(self.paths["dflash2"]))

    def test_a_failing_pack_tool_leaves_the_mtp_engine_ready(self):
        self.checkpoint()
        with self.assertRaisesRegex(strata_q4_prep.PrepareError, "dflash2_pack.py exited with code 2: boom"):
            self.prepare(FakeTools(fail="dflash2_pack.py"), models_dir=self.models)
        self.assertFalse(os.path.exists(self.paths["dflash2"]))
        self.assertIsNone(helpers.q4_adapter(self.dir).preparation(self.descriptor))

    def test_force_makes_the_dflash2_pack_again(self):
        self.checkpoint()
        self.prepare(models_dir=self.models)
        tools, done = self.prepare(models_dir=self.models, force=True)
        self.assertEqual(len(done), 7)
        self.assertEqual([os.path.basename(call[0]) for call in tools.calls][-1], "dflash2_pack.py")

    def test_a_failing_tool_stops_the_run_and_leaves_no_half_file(self):
        with self.assertRaisesRegex(strata_q4_prep.PrepareError, "qwen4_split_gguf.py exited with code 2: boom"):
            self.prepare(FakeTools(fail="qwen4_split_gguf.py"))
        self.assertFalse(os.path.exists(self.paths["trunk"]))
        with self.assertRaisesRegex(strata_q4_prep.PrepareError, "iq_pack.py"):
            self.prepare(FakeTools(fail="iq_pack.py"))
        self.assertTrue(os.path.isfile(self.paths["trunk"]))  # the finished trunk stays: the next run goes on from the pack
        tools, done = self.prepare()
        self.assertEqual([os.path.basename(call[0]) for call in tools.calls],
                         ["iq_pack.py", "mtp_fetch.py", "mtp_fetch.py", "mtp_pack.py", "mtp_rt.py", "qwen4_neutral_profile.py"])

    def test_refusals_before_any_tool_runs(self):
        tools = FakeTools()
        flash = classify.classify(fixtures.qwen4exp_gguf(self.models, name="Flash.gguf"))
        for descriptor, message in ((flash, "not a Qwen4-35B-A3B file the compiled shape reads"),
                                    ({**self.descriptor, "ple_file": None}, "per_layer_token_embd.weight")):
            with self.assertRaisesRegex(strata_q4_prep.PrepareError, message):
                strata_q4_prep.Preparation(descriptor, self.python, self.root, run=tools, log=lambda line: None).prepare()
        with self.assertRaisesRegex(strata_q4_prep.PrepareError, "build-strata-q4.sh makes the venv"):
            strata_q4_prep.Preparation(self.descriptor, os.path.join(self.dir, "none"), self.root, run=tools).prepare()
        pack_tool = os.path.join(self.root, "terminal", "tools", "iq_pack.py")
        os.remove(pack_tool)
        with self.assertRaisesRegex(strata_q4_prep.PrepareError, "iq_pack.py is missing"):
            strata_q4_prep.Preparation(self.descriptor, self.python, self.root, run=tools).prepare()
        open(pack_tool, "w").close()
        os.remove(os.path.join(self.lists, "gpt2-qwen4-1000.txt"))
        with self.assertRaisesRegex(strata_q4_prep.PrepareError, "no draft vocabulary"):
            strata_q4_prep.Preparation(self.descriptor, self.python, self.root, run=FakeTools(), log=lambda line: None).prepare()
        self.assertEqual(tools.calls, [])

    def test_run_tool_reports_the_last_lines_of_a_failing_tool(self):
        script = os.path.join(self.dir, "tool.py")
        with open(script, "w") as stream:
            stream.write("import sys\nprint('reading')\nprint('Traceback...')\nprint('ValueError: no MTP block')\nsys.exit(3)\n")
        with self.assertRaisesRegex(strata_q4_prep.PrepareError, r"tool.py exited with code 3: .*ValueError: no MTP block"):
            strata_q4_prep.run_tool([sys.executable, "-B", script])
        strata_q4_prep.run_tool([sys.executable, "-B", "-c", "pass"])

    def test_the_command_line(self):
        loaded = {"strata_q4": {"python": self.python, "root": self.root}}
        errors = []
        with mock.patch.object(strata_q4_prep.config_module, "load", return_value=loaded), \
                mock.patch.object(strata_q4_prep, "run_tool", FakeTools()) as tools:
            self.assertEqual(strata_q4_prep.main([self.descriptor["path"]]), 0)
            self.assertEqual(len(tools.calls), 7)
            self.assertEqual(strata_q4_prep.main([self.descriptor["path"]]), 0)  # nothing to do
            self.assertEqual(len(tools.calls), 7)
            self.assertEqual(strata_q4_prep.main(["--force", self.descriptor["path"]]), 0)
            self.assertEqual(len(tools.calls), 14)
            with mock.patch("sys.stderr") as stderr:
                self.assertEqual(strata_q4_prep.main([os.path.join(self.dir, "none.gguf")]), 1)
                errors.append("".join(call.args[0] for call in stderr.write.call_args_list))
        self.assertIn("does not exist", errors[0])

    def test_the_script_runs_the_module(self):
        script = os.path.join(REPO, "scripts", "strata-q4-prep.sh")
        self.assertTrue(os.access(script, os.X_OK))
        done = subprocess.run([script, "--help"], capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--force", done.stdout)
        for build in ("build-strata-q4.sh", "strata-q4-prep.sh"):
            self.assertEqual(subprocess.run(["bash", "-n", os.path.join(REPO, "scripts", build)]).returncode, 0, build)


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
        adapter = helpers.q4_adapter(self.dir)
        port = self.start("strata", "--fake-load-s", "1.5")
        time.sleep(0.3)
        self.assertFalse(adapter.is_ready(port))
        self.assertTrue(helpers.wait_until(lambda: adapter.is_ready(port), 10))

    def test_the_health_body_must_be_upstreams(self):
        port = self.start("llama")
        self.assertTrue(helpers.wait_until(lambda: helpers.llama_adapter(self.dir).is_ready(port), 10))
        self.assertFalse(helpers.q4_adapter(self.dir).is_ready(port))


class ConfigurationTest(Case):
    def test_defaults(self):
        loaded = config.load(env={}, file_path=os.path.join(self.dir, "none.json"))
        q4_config = loaded["strata_q4"]
        cache = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "firemine")
        self.assertEqual(q4_config["root"], os.path.join(cache, "strata-q4"))  # its own checkout, not strata's
        self.assertNotEqual(q4_config["root"], loaded["strata"]["root"])
        self.assertEqual(q4_config["exe"], os.path.join(config.REPO_ROOT, "build-strata-q4", "strata"))
        self.assertTrue(q4_config["python"].endswith("venv-strata-q4/bin/python"))
        self.assertEqual({k: q4_config[k] for k in ("kv_type", "kv_resident_cells", "spec", "dflash2_spec", "extra_args", "env", "port_base")},
                         {"kv_type": "q4_0", "kv_resident_cells": 32768, "spec": 4, "dflash2_spec": 8, "extra_args": [], "env": {},
                          "port_base": 18160})
        self.assertEqual(engines.from_config(loaded)["strata-q4"].models_dir, loaded["models_dir"])  # where a DFlash2 checkpoint is looked for
        ports = {section["port_base"] for section in (loaded["strata"], loaded["strata_inkling"], loaded["comfyui"], loaded["sdcpp"],
                                                       q4_config, *loaded["llama"].values())}
        self.assertEqual(len(ports), 11)  # one port base for each engine, the six llama.cpp ones among them

    def test_environment_and_file(self):
        path = os.path.join(self.dir, "config.json")
        with open(path, "w") as stream:
            json.dump({"strata_q4": {"spec": 6, "dflash2_spec": 5, "extra_args": ["--spec-min-p", "0.7"], "env": {"STRATA_X": "1"}}}, stream)
        loaded = config.load(env={"FIREMINE_STRATA_Q4_EXE": "/e/strata", "FIREMINE_STRATA_Q4_PYTHON": "/e/python",
                                  "FIREMINE_STRATA_Q4_ROOT": "/e/checkout"}, file_path=path)
        self.assertEqual({k: loaded["strata_q4"][k] for k in ("exe", "python", "root", "spec", "kv_type")},
                         {"exe": "/e/strata", "python": "/e/python", "root": "/e/checkout", "spec": 6, "kv_type": "q4_0"})
        adapter = engines.from_config(loaded)["strata-q4"]
        self.assertEqual((adapter.exe, adapter.python, adapter.root, adapter.spec, adapter.extra_args, adapter.env),
                         ("/e/strata", "/e/python", "/e/checkout", 6, ["--spec-min-p", "0.7"], {"STRATA_X": "1"}))
        self.assertEqual((adapter.kv_type, adapter.kv_resident_cells, adapter.port_base, adapter.dflash2_spec), ("q4_0", 32768, 18160, 5))
        self.assertNotIn("strata-q4", engines.from_config({k: v for k, v in loaded.items() if k != "strata_q4"}))


class LauncherTest(Case):
    """The Control Center's start of a Qwen4 model on the fake engine: the decision it takes, the files it checks."""

    def setUp(self):
        super().setUp()
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"), "port": 0},
                               env={}, file_path=os.path.join(self.dir, "none.json"))
        self.supervisor = supervisor.Supervisor(self.cfg["state_dir"], helpers.patient(20), 2, 0.05)
        self.adapter = helpers.q4_adapter(self.dir, "--fake-chunk-delay-s", "0.01")
        self.hardware = fixtures.fake_hardware(vram_mib=24560, ram_available_mib=56 * 1024)
        self.app = httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]), self.supervisor,
                             {"strata-q4": self.adapter, "llama-vulkan": helpers.llama_adapter(self.dir)}, lambda: self.hardware)
        self.models = os.path.join(self.dir, "models")
        os.makedirs(self.models)

    def tearDown(self):
        self.supervisor.shutdown()
        super().tearDown()

    def run_file(self, model_id):
        with open(self.adapter.config_path(model_id)) as stream:
            return json.load(stream)

    def test_starts_a_prepared_model_with_the_matrix_s_choices(self):
        model = helpers.q4_model(self.models)
        entry = self.app.register(model["path"], {})
        self.assertEqual(entry["decision"]["choice"], "strata-q4")  # the only engine with an estimate
        status = self.app.start_engine(entry["id"], None, {})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        self.assertEqual(self.supervisor.status()["engine"], "strata-q4")
        run_file = self.run_file(entry["id"])
        self.assertEqual(run_file["arch"], "qwen4exp_q4_lite")
        args = run_file["args"]
        # the matrix's suggestion: the trained length (`strata_q4_context_tokens`, not the 65536-token cap of the other engines), K/V streaming
        # past the 32768 cells kept, the reserve, the window
        self.assertEqual([args[args.index(flag) + 1] for flag in ("--max-context", "--kv-resident", "--kv", "--spec", "--vram-reserve-mib")],
                         ["1048576", "32768", "q4_0", "4", "512"])
        self.assertEqual(status["argv"][1], self.adapter.server)

    def test_a_context_asked_for_is_decided_again(self):
        """The argv alone cannot tell the row made again for the context from the number merged into the default row (strata-q4's
        `--expert-cache auto` and the 32768 cells are the same either way), so the decision is watched: asked for at that context, and
        what the launch records is that row's configuration, not the default's with the number put in."""
        model = helpers.q4_model(self.models)
        entry = self.app.register(model["path"], {})
        with mock.patch.object(self.app, "decide", wraps=self.app.decide) as decide:
            self.app.start_engine(entry["id"], "strata-q4", {"max_context": 524288})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)))
        # the default's, then the one for the context (and for no drafter: the default one)
        self.assertEqual([call.args[2:] for call in decide.call_args_list], [(), (524288, None, {})])  # no request: strata-q4 has no start option that changes its memory beyond these
        args = self.run_file(entry["id"])["args"]
        self.assertEqual(args[args.index("--max-context") + 1], "524288")
        self.assertEqual(args[args.index("--kv-resident") + 1], "32768")
        # a context inside the cells kept: the row for it has no K/V streaming, where the default row's 32768 cells would have been merged in
        self.supervisor.stop(wait=True)
        self.app.start_engine(entry["id"], "strata-q4", {"max_context": 16384})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)))
        self.assertNotIn("kv_resident", self.app._launches[entry["id"]]["options"])
        self.assertNotIn("--kv-resident", self.run_file(entry["id"])["args"])
        self.assertEqual(self.app._launches[entry["id"]]["options"]["max_context"], 16384)

    def test_an_unprepared_model_is_not_runnable_and_the_error_says_what_to_run(self):
        model = helpers.q4_model(self.models, prepared=False)
        entry = self.app.register(model["path"], {})
        row = entry["decision"]["engines"]["strata-q4"]
        self.assertEqual((row["eligible"], row["runnable"]), (True, False))
        self.assertEqual(entry["decision"]["choice"], "llama-vulkan")  # the runnable engine
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(entry["id"], "strata-q4", {})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "engine_not_runnable"))
        self.assertIn("scripts/strata-q4-prep.sh", raised.exception.message)
        helpers.make_prepared(model["descriptor"])  # made after the launcher started: seen at the next decision
        self.assertTrue(self.app.models()[0]["decision"]["engines"]["strata-q4"]["runnable"])

    def small_card(self, ram_available_mib=56 * 1024):
        """A card whose VRAM holds a third of the fixture's experts, so the rest are held in RAM."""
        self.hardware = fixtures.fake_hardware(vram_mib=7500, ram_available_mib=ram_available_mib)

    def test_a_model_whose_experts_do_not_fit_starts_in_the_resident_mode(self):
        self.small_card()
        entry = self.app.register(helpers.q4_model(self.models)["path"], {})
        row = entry["decision"]["engines"]["strata-q4"]
        self.assertLess(row["estimate"]["cache_slots"][0], row["estimate"]["cache_slots"][1])
        self.assertEqual((row["config"]["resident_experts"], row["config"]["conversation_cache_mib"]), (True, 2048))
        with mock.patch.object(supervisor, "drop_page_cache", wraps=supervisor.drop_page_cache) as dropped:
            self.app.start_engine(entry["id"], None, {})
            self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        run_file = self.run_file(entry["id"])
        args = run_file["args"]
        self.assertEqual((args[args.index("--pack") + 1], args[args.index("--ple-io") + 1], args[args.index("--conversation-cache-mib") + 1]),
                         (os.path.join(self.models, "strata", "pack-resident"), "ram", "2048"))
        self.assertTrue(set(["--resident-experts", "--adapt-async"]) <= set(args))
        self.assertEqual(run_file["env"]["STRATA_PLE_ANON_RAM"], "1")
        self.assertEqual(self.app._launches[entry["id"]]["options"]["resident_experts"], True)  # the launch records the row it used
        self.assertIn(os.path.join(self.models, "strata", "trunk40.gguf"), dropped.call_args_list[0][0][0])
        self.assertTrue(any("page cache of" in line and "files dropped before the start" in line for line in self.supervisor.logs()))

    def drop_lists(self, entry_id, options=None):
        """The paths a start of `entry_id` hands to the page cache drop before the process starts, one list per call: the guard's samples drop
        the engine's own files again while it starts, and those calls are not this list's."""
        with mock.patch.object(supervisor, "drop_page_cache", wraps=supervisor.drop_page_cache) as dropped:
            self.app.start_engine(entry_id, None, options or {})
            self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        calls = [call.args[0] for call in dropped.call_args_list]
        return calls[:1]

    def test_a_resident_start_drops_the_cache_of_every_registered_model_and_its_own(self):
        """2026-12-06: the Q8 did not load twice after an overgear series had read another model's file into the cache."""
        self.small_card()
        other = os.path.join(self.dir, "other-models")
        os.makedirs(other)
        small = self.app.register(helpers.llama_model(other, "small.gguf")["path"], {})
        entry = self.app.register(helpers.q4_model(self.models)["path"], {})
        self.assertTrue(entry["decision"]["engines"]["strata-q4"]["runnable"])
        (lists,) = self.drop_lists(entry["id"])
        self.assertEqual(self.app._launches[entry["id"]]["options"]["resident_experts"], True)
        self.assertIn(os.path.join(other, "small.gguf"), lists)  # another model's
        self.assertIn(os.path.join(self.models, "strata", "trunk40.gguf"), lists)  # its own, as the adapter lists them
        self.assertEqual(set(q4.page_cache_files(self.app.registry.get(entry["id"])["descriptor"])) - set(lists), set())
        self.assertIsNone(self.app.registry.get(small["id"])["error"])

    def test_a_start_that_is_not_resident_drops_nothing(self):
        other = os.path.join(self.dir, "other-models")
        os.makedirs(other)
        self.app.register(helpers.llama_model(other, "small.gguf")["path"], {})
        entry = self.app.register(helpers.q4_model(self.models)["path"], {})
        self.assertFalse(entry["decision"]["engines"]["strata-q4"]["config"].get("resident_experts"))  # the experts all fit the card
        self.assertEqual(self.drop_lists(entry["id"]), [])
        self.assertFalse(any("page cache" in line for line in self.supervisor.logs()))

    def test_a_registered_model_whose_file_is_gone_is_skipped(self):
        self.small_card()
        other = os.path.join(self.dir, "other-models")
        os.makedirs(other)
        gone = self.app.register(helpers.llama_model(other, "gone.gguf")["path"], {})
        kept = self.app.register(helpers.llama_model(other, "kept.gguf")["path"], {})
        entry = self.app.register(helpers.q4_model(self.models)["path"], {})
        os.remove(os.path.join(other, "gone.gguf"))
        (lists,) = self.drop_lists(entry["id"])
        self.assertNotIn(os.path.join(other, "gone.gguf"), lists)
        self.assertIn(os.path.join(other, "kept.gguf"), lists)
        self.assertIsNotNone(self.app.registry.get(gone["id"])["error"])  # the registry saw it too
        self.assertIsNone(self.app.registry.get(kept["id"])["error"])

    def test_the_files_of_a_picture_model_and_a_prepared_qwen4_model_are_listed_too(self):
        """Not only language-model shards: a companion of an image or video model, and what strata-q4's preparation left beside a Qwen4 file."""
        prepared = helpers.q4_model(self.models)
        self.app.register(prepared["path"], {})
        files = self.app.registered_cache_files()
        self.assertTrue(set(prepared["descriptor"]["files"]) <= set(files))
        self.assertIn(os.path.join(self.models, "strata", "trunk40.gguf"), files)
        self.assertTrue(all(os.path.isfile(path) for path in files))
        entry = {"descriptor": {"files": ["/a/image.gguf"], "arch": "x", "media": {"files": {"vae": {"path": "/a/vae.safetensors"}, "text": None}}}}
        with mock.patch.object(self.app.registry, "list", return_value=[entry]), mock.patch.object(os.path, "isfile", return_value=True):
            self.assertEqual(self.app.registered_cache_files(), ["/a/image.gguf", "/a/vae.safetensors"])

    def test_ram_that_is_short_is_not_runnable_and_the_error_says_how_much(self):
        self.small_card(ram_available_mib=3 * 1024)
        entry = self.app.register(helpers.q4_model(self.models)["path"], {})
        row = entry["decision"]["engines"]["strata-q4"]
        self.assertEqual((row["supported"], row["eligible"], row["runnable"]), (True, False, False))
        self.assertNotEqual(entry["decision"]["choice"], "strata-q4")
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(entry["id"], "strata-q4", {})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "engine_not_runnable"))
        self.assertIn("at least 3 GiB must be left", raised.exception.message)
        self.assertEqual(self.supervisor.status()["state"], "stopped")

    def test_the_resident_mode_is_counted_with_the_ram_a_running_engine_holds(self):
        """A model that is running must not turn "not runnable" because its own RAM is no longer available (httpd.decision_hardware)."""
        self.small_card()
        entry = self.app.register(helpers.q4_model(self.models)["path"], {})
        self.app.start_engine(entry["id"], None, {})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)))
        self.assertTrue(self.app.models()[0]["decision"]["engines"]["strata-q4"]["runnable"])

    def test_the_drafter_option_makes_the_row_and_the_run_config_for_dflash2(self):
        model = helpers.q4_model(self.models)
        entry = self.app.register(model["path"], {})
        self.assertEqual(entry["decision"]["engines"]["strata-q4"]["config"]["drafter"], "mtp")
        with self.assertRaises(httpd.ApiError) as raised:  # no pack yet: asked for, not replaced by the MTP layer
            self.app.start_engine(entry["id"], "strata-q4", {"drafter": "dflash2"})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "bad_options"))
        self.assertIn("drafter dflash2 cannot run: strata/dflash2.pack is missing: no DFlash2 checkpoint fits this model", raised.exception.message)
        self.assertEqual(self.supervisor.status()["state"], "stopped")
        helpers.make_dflash2_pack(model["descriptor"])  # made after the launcher started: seen when it is asked for
        with mock.patch.object(self.app, "decide", wraps=self.app.decide) as decide:
            self.app.start_engine(entry["id"], "strata-q4", {"drafter": "dflash2"})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        self.assertEqual([call.args[2:] for call in decide.call_args_list], [(), (None, "dflash2", {})])  # the row is made again for the drafter
        run_file = self.run_file(entry["id"])
        self.assertEqual((run_file["drafting"], run_file["dflash2"]["pack"]), ("dflash2", os.path.join(self.models, "strata", "dflash2.pack")))
        self.assertEqual(run_file["args"][run_file["args"].index("--spec") + 1], "8")  # the row's window for this drafter
        self.assertNotIn("--mtp", run_file["args"])
        self.assertEqual(self.app._launches[entry["id"]]["options"]["drafter"], "dflash2")
        self.supervisor.stop(wait=True)
        self.app.start_engine(entry["id"], "strata-q4", {"drafter": "mtp"})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)))
        self.assertNotIn("drafting", self.run_file(entry["id"]))
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(entry["id"], "strata-q4", {"drafter": "dflash3"})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "bad_options"))

    def test_a_context_past_what_the_engine_serves_is_refused(self):
        entry = self.app.register(helpers.q4_model(self.models)["path"], {})
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(entry["id"], "strata-q4", {"max_context": 2097152})  # 2 x the trained 1048576
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "bad_options"))
        self.assertIn("trained length", raised.exception.message)
        self.assertEqual(self.supervisor.status()["state"], "stopped")


class CalibrationTest(Case):
    """Calibration against the strata-q4 adapter: both engines of a Qwen4-35B-A3B model are started on the fake engines, measured with
    the quick suite, recorded under their own names, and the faster one is kept (the matrix's own pending list is in test_matrix.py)."""

    def setUp(self):
        super().setUp()
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"), "port": 0},
                               env={}, file_path=os.path.join(self.dir, "none.json"))
        self.supervisor = supervisor.Supervisor(self.cfg["state_dir"], helpers.patient(20), 2, 0.05)
        self.models = os.path.join(self.dir, "models")
        os.makedirs(self.models)
        self.model = helpers.q4_model(self.models)

    def tearDown(self):
        self.supervisor.shutdown()
        super().tearDown()

    def launcher(self, q4_args, llama_args):
        adapters = {"strata-q4": helpers.q4_adapter(self.dir, *q4_args), "llama-vulkan": helpers.llama_adapter(self.dir, *llama_args)}
        app = httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]), self.supervisor, adapters,
                        lambda: fixtures.fake_hardware(vram_mib=24560, ram_available_mib=56 * 1024))
        app.calibrator.poll_s = 0.02
        return app, app.register(self.model["path"], {})["id"]

    def finished(self, app):
        self.assertTrue(helpers.wait_until(lambda: not app.calibrator.running(), timeout=60))
        return app.calibrator.job()

    def test_measures_strata_q4_and_keeps_the_fastest(self):
        app, model_id = self.launcher(("--fake-chunk-delay-s", "0.002"), ("--fake-chunk-delay-s", "0.02"))
        self.assertEqual(app.models()[0]["decision"]["calibration"], {"needed": True, "pending": ["strata-q4", "llama-vulkan"]})
        app.calibrate(model_id, True, False)
        job = self.finished(app)
        self.assertEqual((job["state"], job["choice"]), ("done", "strata-q4"), job)
        self.assertEqual([(step["engine"], step["state"]) for step in job["engines"]],
                         [("strata-q4", "measured"), ("llama-vulkan", "measured")])
        records = app.benchdb.records()
        self.assertEqual(sorted(record["engine"] for record in records), ["llama-vulkan", "strata-q4"])
        self.assertEqual({record["suite"] for record in records}, {"quick"})
        speeds = {step["engine"]: step["decode_tok_s"] for step in job["engines"]}
        self.assertGreater(speeds["strata-q4"], speeds["llama-vulkan"])  # the fake that streams faster
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)))  # the fastest is started, from its own run config
        self.assertEqual(self.supervisor.status()["engine"], "strata-q4")
        self.assertTrue(os.path.isfile(app.adapters["strata-q4"].config_path(model_id)))
        decision = app.models()[0]["decision"]
        self.assertEqual((decision["choice"], decision["basis"], decision["calibration"]["needed"]), ("strata-q4", "measured", False))
        self.assertEqual(decision["engines"]["strata-q4"]["measured"]["decode_tok_s"]["median"], speeds["strata-q4"])

    def test_the_slower_strata_q4_is_not_kept(self):
        app, model_id = self.launcher(("--fake-chunk-delay-s", "0.02"), ("--fake-chunk-delay-s", "0.002"))
        app.calibrate(model_id, True, False)
        job = self.finished(app)
        self.assertEqual(job["choice"], "llama-vulkan")
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)))
        self.assertEqual(self.supervisor.status()["engine"], "llama-vulkan")

    def test_a_strata_q4_that_does_not_start_is_recorded_as_failed(self):
        app, model_id = self.launcher(("--fake-load-s", "30", "--fake-die-after-s", "0.2"), ("--fake-chunk-delay-s", "0.002"))
        app.calibrate(model_id, False, False)
        job = self.finished(app)
        self.assertEqual([step["state"] for step in job["engines"]], ["failed", "measured"], job)
        self.assertEqual(job["choice"], "llama-vulkan")
        row = app.models()[0]["decision"]["engines"]["strata-q4"]
        self.assertEqual((row["eligible"], row["runnable"]), (False, False))
        self.assertEqual(row["gates"][-1]["code"], "calibration")


if __name__ == "__main__":
    unittest.main()
