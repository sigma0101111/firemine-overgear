import json
import os
import socket
import tempfile
import time
import unittest

from firemine import engines
from firemine.engines import StrataAdapter
from firemine.supervisor import free_port

from . import fixtures, helpers, ports


PATHS = {"exe": "x", "python": "y", "root": "z", "profile_dir": "p", "tuning_dir": "t"}  # what from_config needs of a config


class StrataAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_config_and_argv(self):
        adapter = helpers.strata_adapter(self.dir)
        model = helpers.strata_model(self.dir)
        options = {"max_context": 32768, "kv": "int8", "resident_budget_gib": 96, "vram_reserve_mib": 3072}
        spec = adapter.build_launch(model, options, 18200)
        path = adapter.config_path(model["id"])
        # upstream's server, from the pinned checkout (the same file strata-inkling runs)
        self.assertEqual(spec.argv, [adapter.python, os.path.join(adapter.root, "terminal", "serve", "server.py"),
                                     "--engine", "strata", "--config", path, "--port", "18200", "--host", "127.0.0.1",
                                     "--no-api-key", "--offline"])
        self.assertEqual(spec.cwd, adapter.root)
        config = json.loads(spec.files[path])
        self.assertEqual(set(config), {"exe", "args", "cwd", "tokenizer", "model_name", "host", "gpu", "backend", "drafting",
                                       "env", "log"})  # no user_args: the MTP, not DFlash2
        self.assertEqual((config["host"], config["backend"], config["gpu"], config["cwd"]),
                         ("127.0.0.1", "hip", 0, adapter.root))
        self.assertEqual(config["model_name"], model["id"])  # the registry id: what /v1/models lists and the clients send
        self.assertEqual(config["drafting"], "mtp")
        self.assertEqual(config["log"], os.path.join(adapter.state_dir, "logs", "strata-engine-%s.log" % model["id"]))
        pack = model["descriptor"]["strata"]["pack_dir"]
        self.assertEqual(config["tokenizer"], os.path.join(pack, "tokenizer"))
        args = config["args"]
        self.assertEqual(args[args.index("--pack") + 1], pack)
        self.assertEqual(args[args.index("--native") + 1], model["path"])
        self.assertEqual(args[args.index("--expert-profile") + 1], os.path.join(adapter.profile_dir, "expert-profile.bin"))
        for flag, value in (("--kv", "int8"), ("--max-context", "32768"), ("--resident-budget-gib", "96"),
                            ("--vram-reserve-mib", "3072"), ("--expert-cache", "auto"), ("--adapt-async", "1")):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertNotIn("--mtp", args)
        self.assertEqual(args[args.index("--spec") + 1], "4")  # a native pack is refused without a verify window
        for flag in ("--rope-scaling", "--rope-scale", "--yarn-orig-ctx", "--kv-resident"):
            self.assertNotIn(flag, args)

    def test_what_upstream_does_not_take_is_not_passed(self):
        adapter = helpers.strata_adapter(self.dir)
        model = helpers.strata_model(self.dir)
        dflash2_dir = os.path.join(self.dir, "dflash2")
        os.makedirs(dflash2_dir)
        open(os.path.join(dflash2_dir, "qwen3.8-flash-next-dflash2.q4_0-selq4.pack"), "w").close()
        adapter.mtp_dir, adapter.dflash2_dir = os.path.join(self.dir, "mtp"), dflash2_dir
        os.makedirs(adapter.mtp_dir)
        open(os.path.join(adapter.mtp_dir, "draft_vocab.bin"), "w").close()
        for drafter in ("mtp", "dflash2"):
            adapter.drafter = drafter
            config = adapter.run_config(model, {"file_tier": "direct"})
            for refused in ("--ple-io", "--draft-conf-sampled"):  # upstream's parser stops at them
                self.assertNotIn(refused, config["args"])
            self.assertNotIn("STRATA_DF2_SAMPLE", config["env"])  # inert upstream
            self.assertEqual(config["env"]["STRATA_ENGINE_NICE"], "0")  # upstream nices the engine +5 beside an iGPU
            self.assertNotIn("HIP_VISIBLE_DEVICES", config["env"])  # the server sets it from backend and gpu
            self.assertEqual(adapter.run_config(model, {"gpu": 1})["gpu"], 1)

    def test_built_needs_the_binary_the_venv_and_the_checkout_server(self):
        adapter = helpers.strata_adapter(self.dir)
        self.assertTrue(adapter.is_built())
        self.assertEqual(adapter.describe()["root"], adapter.root)
        os.remove(adapter.server)  # the pinned checkout is not there (scripts/build-strata.sh has not run)
        self.assertFalse(adapter.is_built())
        open(adapter.server, "w").close()
        os.remove(adapter.exe)
        self.assertFalse(adapter.is_built())

    def test_yarn_only_past_the_trained_context(self):
        adapter = helpers.strata_adapter(self.dir)
        model = helpers.strata_model(self.dir)  # context_length 262144

        def rope(options):
            args = adapter.run_config(model, options)["args"]
            start = args.index("--rope-scaling") if "--rope-scaling" in args else len(args)
            return args[start:start + 6]

        for options in ({}, {"max_context": 32768}, {"max_context": 262144}):
            self.assertEqual(rope(options), [], options)
        self.assertEqual(rope({"max_context": 524288}),
                         ["--rope-scaling", "yarn", "--rope-scale", "2.0", "--yarn-orig-ctx", "262144"])
        self.assertEqual(rope({"max_context": 393216})[3], "1.5")
        adapter.extra_args = ["--rope-scale", "3"]  # the config's flags come last and win
        self.assertEqual(adapter.run_config(model, {"max_context": 524288})["args"][-2:], ["--rope-scale", "3"])

    def test_kv_type_and_streaming(self):
        adapter = helpers.strata_adapter(self.dir)
        model = helpers.strata_model(self.dir)

        def value(options, flag):
            args = adapter.run_config(model, options)["args"]
            return args[args.index(flag) + 1] if flag in args else None

        self.assertEqual(value({}, "--kv"), "int8")
        adapter.kv_type = "q4_0"
        self.assertEqual(value({}, "--kv"), "q4_0")
        self.assertEqual(value({"kv": "k8v4"}, "--kv"), "k8v4")  # a start option wins
        with self.assertRaises(ValueError):
            StrataAdapter(adapter.exe, adapter.python, adapter.root, self.dir, adapter.profile_dir, adapter.tuning_dir,
                          kv_type="q8")
        self.assertEqual(value({"kv_resident": 32768}, "--kv-resident"), "32768")
        self.assertIsNone(value({"kv_resident": 0}, "--kv-resident"))
        self.assertEqual(adapter.check_options({"kv_resident": 32768}), {"kv_resident": 32768})
        with self.assertRaises(ValueError):
            adapter.check_options({"kv_resident": -1})
        with self.assertRaises(ValueError):  # a context of 0 would override the row's number with the engine's own default
            adapter.check_options({"max_context": 0})

    def test_conversation_cache(self):
        adapter = helpers.strata_adapter(self.dir)
        model = helpers.strata_model(self.dir)
        args = adapter.run_config(model, {"conversation_cache_mib": 8192})["args"]
        self.assertEqual(args[args.index("--conversation-cache-mib") + 1], "8192")
        for options in ({}, {"conversation_cache_mib": 0}):
            self.assertNotIn("--conversation-cache-mib", adapter.run_config(model, options)["args"])
        self.assertEqual(adapter.check_options({"conversation_cache_mib": 4096}), {"conversation_cache_mib": 4096})

    def test_pcie_frac(self):
        adapter = helpers.strata_adapter(self.dir)
        model = helpers.strata_model(self.dir)
        args = adapter.run_config(model, {})["args"]
        self.assertNotIn("--pcie-frac", args)  # the engine's own rule, and its own --pcie-mode
        self.assertNotIn("--pcie-mode", args)
        adapter.pcie_frac = 0.25
        args = adapter.run_config(model, {})["args"]
        self.assertEqual(args[args.index("--pcie-frac") + 1], "0.25")
        self.assertNotIn("--pcie-mode", args)  # direct reads were measured with small shares only
        for small in (0.1, 0):
            adapter.pcie_frac = small
            args = adapter.run_config(model, {})["args"]
            self.assertEqual(args[args.index("--pcie-mode") + 1], "direct")
        for bad in (-0.1, 1.5):
            with self.assertRaises(ValueError):
                StrataAdapter(adapter.exe, adapter.python, adapter.root, self.dir, adapter.profile_dir, adapter.tuning_dir,
                              pcie_frac=bad)
        loaded = {"strata": {**PATHS, "pcie_frac": 0.35}, "state_dir": self.dir,
                  "rocm_path": "/opt/rocm"}
        self.assertEqual(engines.from_config(loaded)["strata"].pcie_frac, 0.35)

    def test_drafter(self):
        mtp_dir = os.path.join(self.dir, "mtp")
        os.makedirs(mtp_dir)
        for name in ("dense.txt", "draft_vocab.bin"):
            open(os.path.join(mtp_dir, name), "w").close()
        adapter = helpers.strata_adapter(self.dir, mtp_dir=mtp_dir)
        model = helpers.strata_model(self.dir)

        def tail(options=None):
            args = adapter.run_config(model, options or {})["args"]
            return args[args.index("--spec"):]

        # the default, auto, without a DFlash2 pack: the MTP layer, the window the options give
        self.assertEqual(tail(), ["--spec", "4", "--spec-min-p", "0.5", "--mtp", mtp_dir])
        self.assertEqual(tail({"spec": 3})[:2], ["--spec", "3"])
        self.assertEqual(adapter.describe()["drafter"], "mtp")
        self.assertEqual(adapter.run_config(model, {})["drafting"], "mtp")
        self.assertNotIn("user_args", adapter.run_config(model, {}))
        # dflash2: its pack and the MTP's draft vocabulary, no MTP layer, the window and confidence measured on this card
        dflash2_dir = os.path.join(self.dir, "dflash2")
        adapter.drafter, adapter.dflash2_dir = "dflash2", dflash2_dir
        self.assertFalse(adapter.dflash2_ready())
        with self.assertRaisesRegex(OSError, "dflash2_fetch.py"):  # reported as a launch failure, no MTP in its place
            adapter.build_launch(model, {}, 18200)
        os.makedirs(dflash2_dir)
        pack = os.path.join(dflash2_dir, "qwen3.8-flash-next-dflash2.q4_0-selq4.pack")
        open(pack, "w").close()
        self.assertTrue(adapter.dflash2_ready())
        dflash2_tail = ["--spec", "6", "--draft", "dflash2", "--draft-model", pack,
                        "--mtp-draft-vocab", os.path.join(mtp_dir, "draft_vocab.bin"), "--draft-conf", "0.5"]
        self.assertEqual(tail({"spec": 4}), dflash2_tail)
        # the server keeps the window, the confidence and the pack over its own rules: they go in user_args
        pinned = ["--spec", "6", "--draft-conf", "0.5", "--draft-model", pack]
        config = adapter.run_config(model, {"spec": 4})
        self.assertEqual((config["drafting"], config["user_args"]), ("dflash2", pinned))
        adapter.drafter = "auto"  # auto takes DFlash2 once its pack is there
        self.assertEqual(tail(), dflash2_tail)
        self.assertEqual(adapter.run_config(model, {})["drafting"], "dflash2")
        self.assertEqual(adapter.describe()["drafter"], "dflash2")
        adapter.drafter = "mtp"
        self.assertEqual(tail(), ["--spec", "4", "--spec-min-p", "0.5", "--mtp", mtp_dir])
        self.assertNotIn("user_args", adapter.run_config(model, {}))
        adapter.drafter = "dflash2"
        adapter.extra_args = ["--draft-conf", "0.65", "--spec", "8"]  # an A/B arm: the config's flags come last and win...
        self.assertEqual(tail()[-4:], ["--draft-conf", "0.65", "--spec", "8"])
        # ...and the server, which puts user_args over the arguments, is given the winning values, not the launcher's own
        self.assertEqual(adapter.run_config(model, {})["user_args"],
                         ["--spec", "8", "--draft-conf", "0.65", "--draft-model", pack])
        os.remove(os.path.join(mtp_dir, "draft_vocab.bin"))
        with self.assertRaisesRegex(OSError, "draft_vocab.bin"):
            adapter.build_launch(model, {}, 18200)
        with self.assertRaises(ValueError):
            StrataAdapter(adapter.exe, adapter.python, adapter.root, self.dir, adapter.profile_dir, adapter.tuning_dir,
                          drafter="eagle")
        loaded = {"strata": {**PATHS, "drafter": "dflash2", "dflash2_dir": dflash2_dir},
                  "state_dir": self.dir, "rocm_path": "/opt/rocm"}
        self.assertEqual((engines.from_config(loaded)["strata"].drafter, engines.from_config(loaded)["strata"].dflash2_dir),
                         ("dflash2", dflash2_dir))
        self.assertEqual(engines.from_config({**loaded, "strata": PATHS})["strata"].drafter,
                         "auto")

    def test_pictures_with_the_one_projector_beside_the_model(self):
        adapter = helpers.strata_adapter(self.dir)
        model = helpers.strata_model(self.dir)
        reader = os.path.join(self.dir, "strata-vision")
        with open(reader, "w") as stream:
            stream.write("#!/bin/sh\nexit 0\n")
        os.chmod(reader, 0o755)
        adapter.vision_exe = reader
        config = adapter.run_config(model, {})
        self.assertNotIn("vision", config)  # no projector beside the model: no pictures
        self.assertNotIn("--vision", config["args"])
        folder = os.path.dirname(model["path"])
        fixtures.write_gguf(os.path.join(folder, "mmproj-text.gguf"), {"general.architecture": "qwen4exp"}, [])  # not a projector
        open(os.path.join(folder, "mmproj-broken.gguf"), "w").close()  # unreadable: not one
        mmproj = fixtures.write_gguf(os.path.join(folder, "mmproj-F-BF16.gguf"), {"general.architecture": "clip"}, [])
        config = adapter.run_config(model, {})
        # the reader on the CPU, started with the first picture; it reads the projector and the text model's header
        self.assertEqual(config["vision"], {"exe": reader, "mmproj": mmproj, "model": model["path"], "gpu": False,
                                            "elastic": True, "max_tokens": 1024})
        self.assertEqual(config["args"].count("--vision"), 1)
        self.assertNotIn("vision", adapter.run_config(model, {"vision": "off"}))  # a start option, and the configuration
        adapter.vision = "off"
        self.assertNotIn("vision", adapter.run_config(model, {}))
        adapter.vision = "cpu"
        fixtures.write_gguf(os.path.join(folder, "mmproj-F-Q8_0.gguf"), {"general.architecture": "clip"}, [])
        self.assertNotIn("vision", adapter.run_config(model, {}))  # two projectors: neither is picked by listing order
        os.remove(os.path.join(folder, "mmproj-F-Q8_0.gguf"))
        adapter.vision_exe = os.path.join(self.dir, "missing")
        self.assertNotIn("vision", adapter.run_config(model, {}))  # the reader is not built
        with self.assertRaises(ValueError):
            adapter.check_options({"vision": "gpu"})
        with self.assertRaises(ValueError):
            StrataAdapter(adapter.exe, adapter.python, adapter.root, self.dir, adapter.profile_dir, adapter.tuning_dir,
                          vision="gpu")
        for tokens in (0, 300.0, True):
            with self.assertRaises(ValueError):
                StrataAdapter(adapter.exe, adapter.python, adapter.root, self.dir, adapter.profile_dir, adapter.tuning_dir,
                              vision_max_tokens=tokens)
        loaded = {"strata": {**PATHS, "vision": "off", "vision_exe": reader, "vision_max_tokens": 300}, "state_dir": self.dir,
                  "rocm_path": "/opt/rocm"}
        strata = engines.from_config(loaded)["strata"]
        self.assertEqual((strata.vision, strata.vision_exe, strata.vision_max_tokens), ("off", reader, 300))
        strata = engines.from_config({**loaded, "strata": PATHS})["strata"]
        self.assertEqual((strata.vision, strata.vision_max_tokens), ("cpu", 1024))

    def test_tuning_table_and_engine_environment(self):
        adapter = helpers.strata_adapter(self.dir)
        model = helpers.strata_model(self.dir)
        # short prompt chunks share their experts with the CPU pool; gfx11 reads the hyper-connections' up projection fused;
        # ROCclr never locks pageable memory in place (the conversation cache's copies; a free of a locked one evicts);
        # the engine is not niced beside an integrated GPU
        share = {"STRATA_PREFILL_CPU_SHARE": "auto", "STRATA_HC_UPMIX": "1", "GPU_PINNED_MIN_XFER_SIZE": "1048576",
                 "STRATA_ENGINE_NICE": "0"}
        self.assertEqual(adapter.run_config(model, {})["env"], share)  # no GPU reading, no ROCm header
        rocm = os.path.join(self.dir, "rocm")
        os.makedirs(os.path.join(rocm, "include", "hipblaslt"))
        with open(os.path.join(rocm, "include", "hipblaslt", "hipblaslt-version.h"), "w") as stream:
            stream.write("#define HIPBLASLT_VERSION_MAJOR     1\n#define HIPBLASLT_VERSION_MINOR     2\n"
                         "#define HIPBLASLT_VERSION_PATCH     2\n#define HIPBLASLT_VERSION_TWEAK     abc-dirty\n")
        tables = adapter.tuning_dir  # not in the checkout: the tables stay in this repository
        for name in ("gfx1201-hipblaslt-100202.txt", "gfx1201-hipblaslt-100500.txt", "gfx1100-hipblaslt-100202.txt"):
            open(os.path.join(tables, name), "w").close()
        adapter.rocm_path, adapter.gfx_of = rocm, {0: "gfx1201", 1: "gfx1200"}.get
        table = os.path.join(tables, "gfx1201-hipblaslt-100202.txt")
        self.assertEqual(adapter.run_config(model, {})["env"], {**share, "STRATA_HIPBLASLT_TUNING": table})
        self.assertEqual(adapter.run_config(model, {"gpu": 1})["env"], share)  # no table for that architecture
        adapter.env = {"STRATA_HIPBLASLT_TUNING": "/my/table.txt", "STRATA_HIP_WMMA": "1",
                       "STRATA_PREFILL_CPU_SHARE": "0", "STRATA_HC_UPMIX": "0",
                       "GPU_PINNED_MIN_XFER_SIZE": "128", "STRATA_PF_FUSED": "0",
                       "STRATA_ENGINE_NICE": "5"}  # the config wins
        self.assertEqual(adapter.run_config(model, {})["env"], adapter.env)

    def test_file_tier(self):
        adapter = helpers.strata_adapter(self.dir)
        model = helpers.strata_model(self.dir)
        for tier, value in (("direct", "1"), ("cached", "0")):
            self.assertEqual(adapter.run_config(model, {"file_tier": tier})["env"]["STRATA_UNBUFFERED_LOAD"], value)
        for options in ({}, {"file_tier": "auto"}):  # the engine decides
            self.assertNotIn("STRATA_UNBUFFERED_LOAD", adapter.run_config(model, options)["env"])
        self.assertEqual(adapter.check_options({"file_tier": "direct"}), {"file_tier": "direct"})
        with self.assertRaises(ValueError):
            adapter.check_options({"file_tier": "mmap"})
        adapter.env = {"STRATA_UNBUFFERED_LOAD": "0"}  # the config wins
        self.assertEqual(adapter.run_config(model, {"file_tier": "direct"})["env"]["STRATA_UNBUFFERED_LOAD"], "0")

    def test_coder_profile_and_mtp(self):
        mtp = os.path.join(self.dir, "mtp", "rt")
        os.makedirs(mtp)
        open(os.path.join(mtp, "dense.txt"), "w").close()
        adapter = helpers.strata_adapter(self.dir, mtp_dir=mtp)
        model = helpers.strata_model(self.dir, experts=256)
        args = adapter.run_config(model, {"spec": 4})["args"]
        self.assertEqual(args[args.index("--expert-profile") + 1], os.path.join(adapter.profile_dir, "expert-profile-coder.bin"))
        self.assertEqual(args[args.index("--mtp") + 1], mtp)
        self.assertEqual(args[args.index("--spec") + 1], "4")


class ReadinessTest(unittest.TestCase):
    """Per-engine readiness against fake servers that load the way the real ones do."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            process.kill()
            process.wait()
        self.tmp.cleanup()

    def start(self, mode, *args):
        port = free_port(ports.port_base("other"))
        self.processes.append(helpers.start_fake(mode, port, *args))
        return port

    def connects(self, port):
        with socket.socket() as probe:
            probe.settimeout(1.0)
            return probe.connect_ex(("127.0.0.1", port)) == 0

    def test_llama_accepts_connections_but_is_not_ready_while_loading(self):
        adapter = helpers.llama_adapter(self.tmp.name)
        port = self.start("llama", "--fake-load-s", "2.5")
        self.assertTrue(helpers.wait_until(lambda: self.connects(port), 5))
        self.assertFalse(adapter.is_ready(port, timeout=0.5))  # connect succeeds, /health answers 503
        self.assertTrue(helpers.wait_until(lambda: adapter.is_ready(port, timeout=0.5), 10))

    def test_strata_refuses_connections_while_loading(self):
        adapter = helpers.strata_adapter(self.tmp.name)
        port = self.start("strata", "--fake-load-s", "1.5")
        time.sleep(0.3)
        self.assertFalse(self.connects(port))
        self.assertFalse(adapter.is_ready(port))
        self.assertTrue(helpers.wait_until(lambda: adapter.is_ready(port), 10))

    def test_strata_readiness_needs_the_strata_health_body(self):
        port = self.start("llama")
        llama = helpers.llama_adapter(self.tmp.name)
        self.assertTrue(helpers.wait_until(lambda: llama.is_ready(port), 10))
        self.assertFalse(helpers.strata_adapter(self.tmp.name).is_ready(port))


if __name__ == "__main__":
    unittest.main()
