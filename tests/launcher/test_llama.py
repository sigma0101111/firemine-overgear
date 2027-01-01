import io
import json
import os
import signal
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from firemine import bench, benchdb, classify, config, engines, httpd, matrix, opencode, registry, supervisor
from firemine.engines import llama as llama_module
from firemine.engines.llama import LlamaAdapter

from . import fixtures, helpers, ports

GIB = 1 << 30
ALL_BUILT = {name: True for name in matrix.ENGINES}


gguf_model = fixtures.small_gguf


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()


class LlamaAdapterTest(Case):
    def test_argv(self):
        adapter = helpers.llama_adapter(self.dir)
        adapter.extra_args = ["--device", "Vulkan0"]
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        spec = adapter.build_launch(model, {"max_context": 32768, "cpu_moe_layers": 12, "spec": 2}, 18111)
        self.assertEqual(spec.argv[1:], ["--model", "/models/m.gguf", "--host", "127.0.0.1", "--port", "18111",
                                         "--alias", "m-1", "--offline", "-np", "1", "--jinja", "-ngl", "all",
                                         "-c", "32768", "--n-cpu-moe", "12", "--spec-type", "draft-mtp",
                                         "--spec-draft-n-max", "2", "--device", "Vulkan0"])
        self.assertTrue(adapter.is_built())
        self.assertFalse(LlamaAdapter("llama-hip", "").is_built())
        self.assertEqual(spec.env_set, {})

    def test_ubatch(self):
        adapter = helpers.llama_adapter(self.dir)
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        argv = adapter.build_launch(model, {"max_context": 524288, "ubatch": 128, "cpu_moe_layers": 1}, 18111).argv
        self.assertEqual(argv[argv.index("-c"):], ["-c", "524288", "-ub", "128", "--n-cpu-moe", "1"])  # -ub follows the context
        self.assertNotIn("-ub", adapter.build_launch(model, {"max_context": 32768}, 18111).argv)  # llama-server's own 512
        self.assertEqual(adapter.check_options({"ubatch": 256}), {"ubatch": 256})
        for bad in ({"ubatch": "256"}, {"ubatch": -1}, {"ubatch": 0}, {"ubatch": True}):  # 0 would drop -ub: llama-server's 512
            with self.assertRaises(ValueError, msg=bad):
                adapter.check_options(bad)

    def test_no_repack(self):
        # a start with host weights beyond the RAM maps the file: -nr keeps llama.cpp from making a second copy of them in anonymous memory
        adapter = helpers.llama_adapter(self.dir)
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        argv = adapter.build_launch(model, {"max_context": 524288, "cpu_moe_layers": 36, "no_repack": True}, 18111).argv
        self.assertEqual(argv[argv.index("-c"):], ["-c", "524288", "--n-cpu-moe", "36", "-nr"])
        for options in ({"max_context": 524288}, {"max_context": 524288, "no_repack": False}, {"max_context": 524288, "no_repack": None}):
            self.assertNotIn("-nr", adapter.build_launch(model, options, 18111).argv, options)
        self.assertEqual(adapter.check_options({"no_repack": True}), {"no_repack": True})
        self.assertEqual(adapter.check_options({"no_repack": False}), {"no_repack": False})
        self.assertEqual(adapter.check_options({"no_repack": None}), {})
        for bad in ({"no_repack": 1}, {"no_repack": "true"}, {"no_repack": 0}):
            with self.assertRaises(ValueError, msg=bad):
                adapter.check_options(bad)

    def test_expert_readahead(self):
        # a start with experts mapped beyond the RAM asks the kernel to read the used ones ahead: patch 0037's GGML_CPU_MOE_WILLNEED
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        adapter = helpers.llama_adapter(self.dir)
        spec = adapter.build_launch(model, {"max_context": 524288, "cpu_moe_layers": 36, "expert_readahead": True}, 18111)
        self.assertEqual(spec.env["GGML_CPU_MOE_WILLNEED"], "1")
        self.assertEqual(spec.env_set, {"GGML_CPU_MOE_WILLNEED": "1"})  # the launch record shows it
        self.assertNotIn("expert_readahead", " ".join(spec.argv))  # an environment variable, not a flag
        for options in ({"max_context": 524288}, {"max_context": 524288, "expert_readahead": False},
                        {"max_context": 524288, "expert_readahead": None}):
            self.assertEqual(adapter.build_launch(model, options, 18111).env_set, {}, options)
        # false is not a way to turn off a variable the environment of the launcher holds: nothing is set, nothing removed
        with mock.patch.dict(os.environ, {"GGML_CPU_MOE_WILLNEED": "1"}):
            spec = adapter.build_launch(model, {"expert_readahead": False}, 18111)
        self.assertEqual((spec.env_set, spec.env["GGML_CPU_MOE_WILLNEED"]), ({}, "1"))
        self.assertEqual(adapter.check_options({"expert_readahead": True}), {"expert_readahead": True})
        self.assertEqual(adapter.check_options({"expert_readahead": False}), {"expert_readahead": False})
        self.assertEqual(adapter.check_options({"expert_readahead": None}), {})
        for bad in ({"expert_readahead": 1}, {"expert_readahead": "true"}, {"expert_readahead": 0}):
            with self.assertRaises(ValueError, msg=bad):
                adapter.check_options(bad)

    def test_every_program_of_a_build_has_the_same_variables_as_its_engine(self):
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        settings = config.defaults()
        for name, flavour in llama_module.FLAVOURS.items():
            with self.subTest(name), mock.patch.object(engines, "vulkan_device_of", return_value="pci-0000_03_00_0!"):
                adapter = engines.llama_adapter(settings, name)
                self.assertEqual(adapter.build_env(), {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "DRI_PRIME": "pci-0000_03_00_0!"} if flavour == "vulkan" else {})
                self.assertEqual(adapter.build_launch(model, {}, 18111).env_set, adapter.build_env())
        owners = LlamaAdapter("llama-vulkan", "/bin/llama-server", env={"DRI_PRIME": None}, vulkan_device_of=lambda gpu: "pci-0000_03_00_0!")
        self.assertEqual(owners.build_env(), {"DRI_PRIME": None})  # the order of the devices is left to Mesa

    def test_short_ubatch(self):
        # larger steps for a prompt while the context in use is short: patch 0048's LLAMA_UBATCH_SHORT
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        adapter = helpers.llama_adapter(self.dir)
        spec = adapter.build_launch(model, {"max_context": 524288, "short_ubatch": "2048:131072"}, 18111)
        self.assertEqual(spec.env_set, {"LLAMA_UBATCH_SHORT": "2048:131072"})
        self.assertNotIn("2048:131072", spec.argv)  # an environment variable, not a flag
        for options in ({}, {"short_ubatch": ""}, {"short_ubatch": None}):
            self.assertEqual(adapter.build_launch(model, options, 18111).env_set, {}, options)
        owners = LlamaAdapter("llama-vulkan", "/bin/llama-server", env={"LLAMA_UBATCH_SHORT": "1024:1000"})  # the user's value wins
        self.assertEqual(owners.build_launch(model, {"short_ubatch": "2048:131072"}, 18111).env_set, {"LLAMA_UBATCH_SHORT": "1024:1000"})
        for good in ({"short_ubatch": "2048:131072"}, {"short_ubatch": "1024:434176,2048:126976"}, {"short_ubatch": ""}, {"ubatch": 256, "short_ubatch": "512:4096"}):
            self.assertEqual(adapter.check_options(good), good)
        for bad in ({"short_ubatch": "2048"}, {"short_ubatch": "2048:"}, {"short_ubatch": "2048:0"}, {"short_ubatch": "2048:1,"}, {"short_ubatch": "2048:1 "},
                    {"short_ubatch": 2048}, {"short_ubatch": "4096:1000"},  # over llama-server's -b
                    {"short_ubatch": "512:1000"}, {"ubatch": 1024, "short_ubatch": "1024:1000"}):  # not over the micro-batch
            with self.assertRaises(ValueError, msg=bad):
                adapter.check_options(bad)

    def test_the_configured_environment_wins_over_expert_readahead(self):
        # the same rule as DRI_PRIME: `llama.<engine>.env` that names the variable, a string or null, is the user's
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        for configured, expected in (("0", "0"), ("2", "2")):
            adapter = LlamaAdapter("llama-vulkan", "/bin/llama-server", env={"GGML_CPU_MOE_WILLNEED": configured})
            spec = adapter.build_launch(model, {"expert_readahead": True}, 18111)
            self.assertEqual((spec.env["GGML_CPU_MOE_WILLNEED"], spec.env_set), (expected, {"GGML_CPU_MOE_WILLNEED": configured}))
        off = LlamaAdapter("llama-vulkan", "/bin/llama-server", env={"GGML_CPU_MOE_WILLNEED": None})
        with mock.patch.dict(os.environ, {"GGML_CPU_MOE_WILLNEED": "1"}):
            spec = off.build_launch(model, {"expert_readahead": True}, 18111)
        self.assertNotIn("GGML_CPU_MOE_WILLNEED", spec.env)  # null removes it, whatever the row asks
        self.assertEqual(spec.env_set, {"GGML_CPU_MOE_WILLNEED": None})
        # another variable of the configured environment does not stop it
        other = LlamaAdapter("llama-vulkan", "/bin/llama-server", env={"RADV_DEBUG": "x"})
        self.assertEqual(other.build_launch(model, {"expert_readahead": True}, 18111).env_set,
                         {"RADV_DEBUG": "x", "GGML_CPU_MOE_WILLNEED": "1"})

    def test_engine_environment(self):
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        with mock.patch.object(engines.hardware, "gpus", return_value=fixtures.fake_hardware()["gpus"]):
            adapters = engines.from_config(config.load(file_path=os.path.join(self.dir, "none.json")))
            self.assertEqual(adapters["llama-vulkan"].env, {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"})  # measured faster
            self.assertEqual(adapters["llama-hip"].env, {})
            spec = adapters["llama-vulkan"].build_launch(model, {}, 18111)
            hip = adapters["llama-hip"].build_launch(model, {}, 18121)
        self.assertEqual(spec.env["GGML_VK_ALLOW_GRAPHICS_QUEUE"], "1")
        self.assertEqual(spec.env.get("PATH"), os.environ.get("PATH"))  # added to the launcher's environment
        # what the launch record keeps; DRI_PRIME shows the Vulkan build the launcher's GPU only
        self.assertEqual(spec.env_set, {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "DRI_PRIME": "pci-0000_03_00_0!"})
        self.assertNotIn("DRI_PRIME", hip.env_set)  # the HIP build does not go through Mesa
        # a user's file: null removes the default (llama.cpp reads it by presence, so "0" would not), and the
        # variables merge
        path = os.path.join(self.dir, "config.json")
        with open(path, "w") as stream:
            json.dump({"llama": {"llama-vulkan": {"env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": None, "RADV_DEBUG": "x"}}}},
                      stream)
        adapter = engines.from_config(config.load(file_path=path))["llama-vulkan"]
        with mock.patch.dict(os.environ, {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}):
            spec = adapter.build_launch(model, {}, 18111)
        self.assertNotIn("GGML_VK_ALLOW_GRAPHICS_QUEUE", spec.env)
        self.assertEqual(spec.env["RADV_DEBUG"], "x")
        with self.assertRaises(ValueError):
            LlamaAdapter("llama-vulkan", "/bin/llama-server", env={"GGML_VK_ALLOW_GRAPHICS_QUEUE": 1})

    def test_the_vulkan_build_sees_the_launchers_gpu_only(self):
        # by PCI address: RADV numbered the integrated GPU Vulkan0 after a reboot, and --device Vulkan0 went there
        root = fixtures.fake_sysfs(self.dir)
        self.assertEqual(engines.vulkan_device_of(0, root), "pci-0000_03_00_0!")
        self.assertIsNone(engines.vulkan_device_of(1, root))  # no such GPU: no selector, Mesa's own order
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        seen = []
        adapter = LlamaAdapter("llama-vulkan", "/bin/llama-server", gpu=1,
                               vulkan_device_of=lambda gpu: seen.append(gpu) or "pci-0000_0b_00_0!")
        self.assertEqual(adapter.build_launch(model, {}, 18111).env["DRI_PRIME"], "pci-0000_0b_00_0!")
        self.assertEqual(seen, [1])  # the configured GPU, asked at each launch
        self.assertNotIn("DRI_PRIME", LlamaAdapter("llama-vulkan", "/bin/llama-server", vulkan_device_of=lambda gpu: None)
                         .build_launch(model, {}, 18111).env_set)
        # the config's env wins: its own selector, or null to leave the order to Mesa
        own = LlamaAdapter("llama-vulkan", "/bin/llama-server", env={"DRI_PRIME": "1"},
                           vulkan_device_of=lambda gpu: "pci-0000_03_00_0!")
        self.assertEqual(own.build_launch(model, {}, 18111).env["DRI_PRIME"], "1")
        off = LlamaAdapter("llama-vulkan", "/bin/llama-server", env={"DRI_PRIME": None},
                           vulkan_device_of=lambda gpu: "pci-0000_03_00_0!")
        with mock.patch.dict(os.environ, {"DRI_PRIME": "pci-0000_03_00_0"}):
            self.assertNotIn("DRI_PRIME", off.build_launch(model, {}, 18111).env)

    def test_mtp_draft_vocabulary(self):
        adapter = helpers.llama_adapter(self.dir)
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        spec = adapter.build_launch(model, {"spec": 3, "draft_vocab": "/lists/v.txt"}, 18111)
        self.assertEqual(spec.env["LLAMA_MTP_DRAFT_VOCAB_FILE"], "/lists/v.txt")
        self.assertEqual(spec.env_set, {"LLAMA_MTP_DRAFT_VOCAB_FILE": "/lists/v.txt"})  # the launch record shows it
        spec = adapter.build_launch(model, {"draft_vocab": "/lists/v.txt"}, 18111)  # no drafts, no list
        self.assertNotIn("LLAMA_MTP_DRAFT_VOCAB_FILE", spec.env)

    def test_option_checks(self):
        adapter = helpers.llama_adapter(self.dir)
        self.assertEqual(adapter.check_options({"max_context": 4096, "spec": None}), {"max_context": 4096})
        for bad in ({"max_context": "big"}, {"max_context": 0}, {"kv_dtype": "fp8"}, {"gpu_layers": True}, {"spec": -1}):
            with self.assertRaises(ValueError):  # a context of 0 would drop -c: llama.cpp takes the model's own, over the row's
                adapter.check_options(bad)
        # 0 is a number for the options that count layers and drafts
        self.assertEqual(adapter.check_options({"gpu_layers": 0, "cpu_moe_layers": 0, "spec": 0}),
                         {"gpu_layers": 0, "cpu_moe_layers": 0, "spec": 0})

    def test_drafter_option_checks(self):
        adapter = helpers.llama_adapter(self.dir)
        for drafter in ("mtp", "dflash2", "dspark"):
            self.assertEqual(adapter.check_options({"drafter": drafter}), {"drafter": drafter})
        self.assertEqual(adapter.check_options({"drafter": None}), {})
        for bad in ({"drafter": "off"}, {"drafter": "DSpark"}, {"drafter": "MTP"}, {"drafter": ""}, {"drafter": 1}, {"drafter": True}):
            with self.assertRaises(ValueError, msg=bad):
                adapter.check_options(bad)
        # the MTP head's list of tokens has no use with another drafter: refused instead of ignored
        self.assertEqual(adapter.check_options({"drafter": "mtp", "draft_vocab": "/l.txt"}), {"drafter": "mtp", "draft_vocab": "/l.txt"})
        for drafter in ("dflash2", "dspark"):
            with self.assertRaises(ValueError) as raised:
                adapter.check_options({"drafter": drafter, "draft_vocab": "/l.txt"})
            self.assertIn("does not go with drafter %s" % drafter, str(raised.exception))
        self.assertEqual(adapter.check_options({"drafter": "dflash2", "spec": 2}), {"drafter": "dflash2", "spec": 2})
        # a drafter asked for with no drafts would start without it, though the row's memory was made for it
        for drafter in ("mtp", "dflash2", "dspark"):
            with self.assertRaises(ValueError) as raised:
                adapter.check_options({"drafter": drafter, "spec": 0})
            self.assertIn("spec 0", str(raised.exception))
        self.assertEqual(adapter.check_options({"spec": 0}), {"spec": 0})  # no drafts at all stays a start option

    def test_the_expert_cache_options_are_flags(self):
        # the start measured in exploration on llama-next-hip (docs/multi-engine.md, "The expert cache"): every trunk expert in RAM, a cache of
        # 8000 MiB on the card, the CPU computing 0.9 of the misses, the experts pinned (`-lm none`), 14 threads
        adapter = LlamaAdapter("llama-next-hip", "/bin/llama-server", moe_cache=True, patched=False)
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        options = {"max_context": 1048576, "cpu_moe_layers": 38, "moe_cache_mib": 8000, "moe_cache_cpu_share": 0.9, "load_mode": "none",
                   "threads": 14, "spec": 1, "draft_ubatch": 128}
        argv = adapter.build_launch(model, options, 18111).argv
        self.assertEqual(argv[argv.index("-c"):], ["-c", "1048576", "--n-cpu-moe", "38", "--moe-cache-mib", "8000", "--moe-cache-cpu-share", "0.9",
                                                   "-lm", "none", "-t", "14", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1",
                                                   "--spec-draft-n-ubatch", "128"])
        # nothing asked, nothing on the command line: llama-server's own defaults (no cache, mmap, every core) stay
        bare = adapter.build_launch(model, {"max_context": 4096, "spec": 1}, 18111).argv
        for flag in ("--moe-cache-mib", "--moe-cache-cpu-share", "-lm", "-t", "--spec-draft-n-ubatch"):
            self.assertNotIn(flag, bare)
        for empty in ({"moe_cache_mib": 0}, {"moe_cache_mib": None, "load_mode": None, "threads": None, "moe_cache_cpu_share": None}):
            self.assertNotIn("--moe-cache-mib", adapter.build_launch(model, empty, 18111).argv, empty)
        self.assertNotIn("--moe-cache-cpu-share", adapter.build_launch(model, {"moe_cache_cpu_share": 0.0}, 18111).argv)  # 0 is its default
        self.assertEqual(adapter.build_launch(model, {"moe_cache_cpu_share": 1}, 18111).argv[-2:], ["--moe-cache-cpu-share", "1"])
        # the draft's micro-batch goes to a draft context, which only a start with drafts has
        self.assertNotIn("--spec-draft-n-ubatch", adapter.build_launch(model, {"draft_ubatch": 128}, 18111).argv)

    def test_the_expert_cache_option_checks(self):
        adapter = LlamaAdapter("llama-next-hip", "/bin/llama-server", moe_cache=True, patched=False)
        good = {"moe_cache_mib": 8000, "moe_cache_cpu_share": 0.9, "load_mode": "none", "threads": 14, "draft_ubatch": 128}
        self.assertEqual(adapter.check_options(good), good)
        self.assertEqual(adapter.check_options({"moe_cache_cpu_share": 1, "load_mode": "mmap", "moe_cache_mib": 0}),
                         {"moe_cache_cpu_share": 1.0, "load_mode": "mmap", "moe_cache_mib": 0})
        self.assertEqual(adapter.check_options({"moe_cache_mib": None, "load_mode": None, "threads": None}), {})
        # a cache of 0 is no cache; a count of threads or a micro-batch of 0 would drop the flag and leave llama.cpp its own choice
        for bad in ({"moe_cache_mib": -1}, {"moe_cache_mib": "8000"}, {"moe_cache_mib": 1.5}, {"moe_cache_mib": True},
                    {"moe_cache_cpu_share": -0.1}, {"moe_cache_cpu_share": 1.1}, {"moe_cache_cpu_share": "0.9"}, {"moe_cache_cpu_share": True},
                    {"moe_cache_cpu_share": float("nan")}, {"threads": 0}, {"threads": -2}, {"threads": "14"}, {"draft_ubatch": 0},
                    {"draft_ubatch": -1}, {"draft_ubatch": "128"}):
            with self.assertRaises(ValueError, msg=bad):
                adapter.check_options(bad)
        # the load modes that make sense here: `none` pins the experts in anonymous memory, `mmap` maps the file; `auto` is mmap, `mlock`,
        # `mmap+mlock` and `dio` are not what was measured or what the matrix plans
        for bad in ({"load_mode": "auto"}, {"load_mode": "mlock"}, {"load_mode": "mmap+mlock"}, {"load_mode": "dio"}, {"load_mode": "NONE"},
                    {"load_mode": ""}, {"load_mode": 1}, {"load_mode": True}):
            with self.assertRaises(ValueError, msg=bad) as raised:
                adapter.check_options(bad)
            self.assertIn("load_mode", str(raised.exception))
        # a micro-batch for the draft context of a start that has no drafts would be dropped: refused, as a drafter with spec 0 is
        self.assertEqual(adapter.check_options({"draft_ubatch": 128, "spec": 1}), {"draft_ubatch": 128, "spec": 1})
        with self.assertRaises(ValueError) as raised:
            adapter.check_options({"draft_ubatch": 128, "spec": 0})
        self.assertIn("spec 0", str(raised.exception))

    def test_the_prompt_cache_is_capped_with_the_engines_own_flag(self):
        # llama-server keeps up to 8192 MiB of the states of the conversations it has left in host RAM (`--cache-ram`, -cram): nothing capped it. The row
        # sizes it to what the RAM allows (`matrix._llama_pinned_ram`), and a start passes -cram N; 0 is none, which also turns --cache-idle-slots off
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        for name in engines.FLAVOURS:
            adapter = LlamaAdapter(name, "/bin/llama-server")
            for mib in (0, 960, 8192):
                argv = adapter.build_launch(model, {"max_context": 4096, "prompt_cache_mib": mib}, 18111).argv
                self.assertEqual(argv[argv.index("-cram"):argv.index("-cram") + 2], ["-cram", str(mib)], (name, mib))
            for bare in ({}, {"prompt_cache_mib": None}):
                self.assertNotIn("-cram", adapter.build_launch(model, {"max_context": 4096, **bare}, 18111).argv, (name, bare))  # its own 8192
            self.assertEqual(adapter.check_options({"prompt_cache_mib": 0}), {"prompt_cache_mib": 0})
            self.assertEqual(adapter.check_options({"prompt_cache_mib": None}), {})
            for bad in (-1, "1024", 1.5, True):  # -1 is llama-server's "no limit": the host RAM is not unbounded
                with self.assertRaises(ValueError, msg=(name, bad)):
                    adapter.check_options({"prompt_cache_mib": bad})
        # the options that change the memory the matrix plans: these are asked again, for the row of the start that is asked for
        adapter = LlamaAdapter("llama-next-hip", "/bin/llama-server", moe_cache=True, patched=False)
        self.assertEqual(adapter.plan_request({"ubatch": 1024, "draft_ubatch": 32, "moe_cache_mib": 0, "load_mode": "none", "prompt_cache_mib": 0, "max_context": 4096,
                                               "threads": 14, "cpu_moe_layers": 0}),
                         {"ubatch": 1024, "draft_ubatch": 32, "cpu_moe_layers": 0, "moe_cache_mib": 0, "load_mode": "none", "prompt_cache_mib": 0})  # a count of 0 is a request too
        self.assertEqual(adapter.plan_request({"prompt_cache_mib": None, "ubatch": None, "cpu_moe_layers": None}), {})
        # no drafts is a request: the row has no drafter to count. A draft length is not: it changes no memory
        self.assertEqual(adapter.plan_request({"spec": 0, "max_context": 4096}), {"spec": 0})
        for options in ({"spec": 3}, {"spec": None}):
            self.assertEqual(adapter.plan_request(options), {}, options)

    def test_a_hip_build_sets_no_variable_that_the_configuration_does_not_name(self):
        # GPU_PINNED_MIN_XFER_SIZE=1048576 stops ROCclr from locking pageable copies in place; it was measured under Strata (27 of 28 requests with a driver
        # pause unset, 0 of 28 set) and never on llama.cpp, whose HIP starts were measured and adopted without it. A default would change those starts,
        # so the HIP builds start with the configuration's `env` and nothing else: overgear's knob `hip_pinned_xfer` is how a campaign measures it
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        with mock.patch.dict(os.environ, {"GPU_PINNED_MIN_XFER_SIZE": "1"}):
            for name in engines.FLAVOURS:
                spec = LlamaAdapter(name, "/bin/llama-server").build_launch(model, {"max_context": 4096, "spec": 1}, 18121)
                self.assertEqual(spec.env_set, {}, name)  # the launch record keeps what was set, and nothing was
                self.assertEqual(spec.env["GPU_PINNED_MIN_XFER_SIZE"], "1", name)  # the launcher's own environment passes through, as for every variable
                own = LlamaAdapter(name, "/bin/llama-server", env={"GPU_PINNED_MIN_XFER_SIZE": "1048576", "RADV_DEBUG": "x"}).build_launch(model, {}, 18121)
                self.assertEqual((own.env["GPU_PINNED_MIN_XFER_SIZE"], own.env_set), ("1048576", {"GPU_PINNED_MIN_XFER_SIZE": "1048576", "RADV_DEBUG": "x"}), name)
                off = LlamaAdapter(name, "/bin/llama-server", env={"GPU_PINNED_MIN_XFER_SIZE": None}).build_launch(model, {}, 18121)
                self.assertNotIn("GPU_PINNED_MIN_XFER_SIZE", off.env, name)
                self.assertEqual(off.env_set, {"GPU_PINNED_MIN_XFER_SIZE": None}, name)

    def test_a_build_without_the_expert_cache_refuses_its_options(self):
        # a server that does not know --moe-cache-mib would end at the start: the two options of the cache are refused (-lm, -t and --spec-draft-n-ubatch are in every build and are not)
        for name in ("llama-vulkan", "llama-hip"):
            adapter = LlamaAdapter(name, "/bin/llama-server")
            self.assertIs(adapter.moe_cache, False)
            for bad in ({"moe_cache_mib": 8000}, {"moe_cache_cpu_share": 0.9}):
                with self.assertRaises(ValueError, msg=(name, bad)) as raised:
                    adapter.check_options(bad)
                self.assertIn("expert cache", str(raised.exception))
                self.assertIn("(/bin/llama-server) does not take --moe-cache-mib", str(raised.exception))
                self.assertIn(name, str(raised.exception))
            # an option that asks for nothing is no request for the cache
            self.assertEqual(adapter.check_options({"moe_cache_mib": 0, "moe_cache_cpu_share": 0}),
                             {"moe_cache_mib": 0, "moe_cache_cpu_share": 0.0})
            self.assertEqual(adapter.check_options({"load_mode": "none", "threads": 14, "draft_ubatch": 128}),
                             {"load_mode": "none", "threads": 14, "draft_ubatch": 128})

    def test_a_build_whose_server_takes_the_flag_takes_the_options_of_the_cache(self):
        # the first pinned build (b12977) has the early cache, which the matrix does not plan by itself (`moe_cache` false) and a start may ask for
        bin_dir = os.path.join(self.dir, "build", "bin")
        os.makedirs(bin_dir)
        server, library = os.path.join(bin_dir, "llama-server"), os.path.join(bin_dir, "libllama-common.so")
        asked = {"moe_cache_mib": 6464, "moe_cache_cpu_share": 0.9}
        for path in (library, server):  # the parser of the command line is in the library beside the program, or in the program of a static build
            with open(server, "wb") as program, open(library, "wb") as parser:
                program.write(b"\x7fELF"), parser.write(b"\x7fELF --moe-cache-mib-per-device\0")
            adapter = LlamaAdapter("llama-vulkan", server)
            self.assertFalse(adapter.has_cache())  # another flag that begins with the same words
            with open(path, "ab") as stream:
                stream.write(b"\0--moe-cache-mib\0")
            self.assertTrue(adapter.has_cache())  # the build was made again: its files are read again
            self.assertIs(adapter.moe_cache, False)
            self.assertEqual(adapter.check_options(asked), asked)
            argv = adapter.build_launch({"id": "m", "path": "/m.gguf", "descriptor": {}}, asked, 18111).argv
            self.assertEqual([argv[argv.index(flag) + 1] for flag in ("--moe-cache-mib", "--moe-cache-cpu-share")], ["6464", "0.9"])
        os.remove(server), os.remove(library)
        self.assertFalse(LlamaAdapter("llama-vulkan", server).has_cache())  # not built
        self.assertFalse(LlamaAdapter("llama-vulkan", "llama-server").has_cache())  # found on PATH: nothing is beside it
        self.assertTrue(LlamaAdapter("llama-next-vulkan", server, moe_cache=True).has_cache())  # the configuration says that the matrix plans one

    def test_dflash2_drafter_argv(self):
        models = os.path.join(self.dir, "models")
        os.makedirs(models)
        target = classify.classify(fixtures.qwen4_gguf(models))
        drafter = fixtures.dflash2_gguf(models, "RadixArk-Q8_0.gguf")
        model = {"id": "qwen4-1", "path": target["path"], "descriptor": target}
        adapter = LlamaAdapter("llama-vulkan", fixtures.engine_wrapper(self.dir, "llama-vulkan", "llama"), kv_type="q4_0",
                               models_dir=models)
        self.assertEqual(adapter.draft_model(target)[0]["path"], drafter)
        options = {"max_context": 524288, "ubatch": 256, "spec": 3}
        spec = adapter.build_launch(model, {**options, "drafter": "dflash2", "draft_vocab": "/lists/v.txt"}, 18111)
        # the target's K/V in q4_0, the drafter's own window left as it is; no MTP flag, no list of tokens
        self.assertEqual(spec.argv[spec.argv.index("-c"):],
                         ["-c", "524288", "-ub", "256", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--spec-type", "draft-dflash2",
                          "-md", drafter, "-ngld", "all", "--spec-draft-n-max", "3"])
        self.assertNotIn("draft-mtp", spec.argv)
        self.assertNotIn("-ctkd", spec.argv)
        self.assertNotIn("LLAMA_MTP_DRAFT_VOCAB_FILE", spec.env)
        self.assertNotIn("LLAMA_MTP_DRAFT_VOCAB_FILE", spec.env_set)
        # the MTP head is what a launch has without the option, or with "mtp": the same arguments as before
        for chosen in ({}, {"drafter": "mtp"}):
            spec = adapter.build_launch(model, {**options, **chosen, "draft_vocab": "/lists/v.txt"}, 18111)
            self.assertEqual(spec.argv[spec.argv.index("--spec-type"):],
                             ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "-ctkd", "q4_0", "-ctvd", "q4_0"])
            self.assertEqual(spec.env["LLAMA_MTP_DRAFT_VOCAB_FILE"], "/lists/v.txt")
        # no drafts at all: nothing of either drafter
        for drafter_option in ("dflash2", "mtp"):
            spec = adapter.build_launch(model, {"max_context": 4096, "drafter": drafter_option}, 18111)
            self.assertNotIn("--spec-type", spec.argv)
            self.assertNotIn("-md", spec.argv)

    def test_dspark_drafter_argv(self):
        """The words of a DSpark drafter: its own kind of draft, the floor on a draft's probability, and its experts on the host when the row says so."""
        target = classify.classify(fixtures.qwen4_gguf(self.dir))
        drafter = fixtures.dspark_gguf(self.dir)
        model = {"id": "qwen4-1", "path": target["path"], "descriptor": target}
        adapter = helpers.llama_adapter(self.dir)
        for on_host, words in ((True, ["-cmoed"]), (False, []), (None, [])):
            argv = adapter.build_launch(model, {"spec": 5, "drafter": "dspark", "draft_cpu_moe": on_host}, 18111).argv
            self.assertEqual(argv[argv.index("--spec-type"):], ["--spec-type", "draft-dspark", "-md", drafter, "-ngld", "all", *words, "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.6"])
        with self.assertRaises(OSError) as raised:  # the file beside the model is of the other kind
            adapter.build_launch(model, {"spec": 3, "drafter": "dflash2"}, 18111)
        self.assertIn("no DFlash2 drafter fits", str(raised.exception))

    def test_what_a_start_drafts_with(self):
        """`drafter_of` is the matrix's own answer (`_llama_drafting`), for who has no row at hand."""
        adapter, folder = helpers.llama_adapter(self.dir), os.path.join(self.dir, "m")
        os.makedirs(folder)
        head, headless = (classify.classify(fixtures.qwen4_gguf(folder, stem=stem, **{"qwen4exp.nextn_predict_layers": layers})) for stem, layers in (("head", 1), ("headless", None)))
        self.assertEqual([adapter.drafter_of(head, {}), adapter.drafter_of(headless, {})], ["mtp", None])
        fixtures.dspark_gguf(folder)
        self.assertEqual([adapter.drafter_of(head, {}), adapter.drafter_of(headless, {}), adapter.drafter_of(headless, {"spec": 2})], ["mtp", "dspark", "dspark"])
        self.assertEqual([adapter.drafter_of(head, {"drafter": "dflash2"}), adapter.drafter_of(headless, {"spec": 0})], ["dflash2", None])

    def test_a_missing_drafter_stops_the_launch(self):
        target = classify.classify(fixtures.qwen4_gguf(self.dir))
        model = {"id": "qwen4-1", "path": target["path"], "descriptor": target}
        adapter = helpers.llama_adapter(self.dir)
        with self.assertRaises(OSError) as raised:  # the supervisor reports it as launch_failed
            adapter.build_launch(model, {"spec": 3, "drafter": "dflash2"}, 18111)
        self.assertIn("no DFlash2 drafter fits", str(raised.exception))

    def test_quantized_kv_cache(self):
        adapter = LlamaAdapter("llama-vulkan", "/bin/llama-server", kv_type="q4_0")
        argv = adapter.build_launch({"id": "m", "path": "/m.gguf", "descriptor": {}}, {"max_context": 262144}, 18111).argv
        self.assertEqual(argv[argv.index("-c"):], ["-c", "262144", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0"])
        self.assertEqual(adapter.kv_bytes_for({}), 0.5625)
        argv = adapter.build_launch({"id": "m", "path": "/m.gguf", "descriptor": {}}, {"max_context": 262144, "spec": 3}, 18111).argv
        self.assertEqual(argv[argv.index("--spec-type"):], ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                                                            "-ctkd", "q4_0", "-ctvd", "q4_0"])  # the MTP head's K/V too
        with self.assertRaises(ValueError):
            LlamaAdapter("llama-vulkan", "/bin/llama-server", kv_type="int8")


class LlamaNextEnginesTest(Case):
    """The second pair of llama.cpp engines (llama-next-vulkan and llama-next-hip, b13448 without patches): the one adapter class, a
    backend table instead of names, the list of architectures a build reads, and the two options that only a patched build honours."""

    BACKENDS = {"llama-vulkan": "vulkan", "llama-hip": "hip", "llama-next-vulkan": "vulkan", "llama-next-hip": "hip", "llama-fm-vulkan": "vulkan", "llama-fm-hip": "hip"}

    def build_dir(self, backend="vulkan", names=None, root=None):
        """A build directory as the build scripts leave it: <dir>/<backend>/bin/llama-server and, with `names`, architectures.txt beside bin/."""
        directory = os.path.join(root or self.dir, backend)
        os.makedirs(os.path.join(directory, "bin"), exist_ok=True)
        if names is not None:
            with open(os.path.join(directory, "architectures.txt"), "w") as stream:
                stream.write("".join(name + "\n" for name in names))
        return os.path.join(directory, "bin", "llama-server")

    def test_the_backend_of_an_engine_comes_from_a_table(self):
        self.assertEqual(dict(engines.FLAVOURS), self.BACKENDS)
        self.assertEqual(engines.WRITTEN, fixtures.WRITTEN_LLAMA)  # the engines of the architectures that overgear writes
        # the matrix has a row for each, the pinned pair first: it wins a tie
        self.assertEqual([name for name in matrix.ENGINES if name in self.BACKENDS], list(self.BACKENDS))

    def test_config_defaults_of_the_pairs(self):
        llama = config.defaults()["llama"]
        self.assertEqual(list(llama), list(self.BACKENDS))
        root = config.REPO_ROOT
        vulkan, hip = llama["llama-next-vulkan"], llama["llama-next-hip"]
        self.assertEqual(vulkan, {"server_bin": os.path.join(root, "build-llama-next", "vulkan", "bin", "llama-server"),
                                  "extra_args": ["--device", "Vulkan0"], "port_base": 18170, "kv_type": "q4_0",
                                  "env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}, "patched": False, "moe_cache": True,
                                  "defer_to": ["llama-vulkan", "llama-hip"]})
        self.assertEqual(hip, {"server_bin": os.path.join(root, "build-llama-next", "hip", "bin", "llama-server"), "extra_args": [],
                               "port_base": 18180, "kv_type": "q4_0", "env": {}, "patched": False, "moe_cache": True,
                               "defer_to": ["llama-vulkan", "llama-hip"]})
        # the third pair is the second's release with patches of overgear's own: the same start, in a build directory of its own, and no engine that it defers to (no other reads its models)
        for backend, base, port in (("vulkan", vulkan, 18200), ("hip", hip, 18210)):
            self.assertEqual(llama["llama-fm-" + backend], {**{key: value for key, value in base.items() if key != "defer_to"}, "port_base": port,
                                                            "server_bin": os.path.join(root, "build-llama-fm", backend, "bin", "llama-server")})
        for name in ("llama-vulkan", "llama-hip"):  # the pinned pair carries firemine's patches, defers to nobody and has the early cache
            self.assertIs(llama[name]["patched"], True)
            self.assertIs(llama[name]["moe_cache"], False)
            self.assertNotIn("defer_to", llama[name])
        self.assertEqual(len({entry["port_base"] for entry in llama.values()}), 6)

    def test_the_servers_can_be_set_from_the_environment(self):
        loaded = config.load(env={"FIREMINE_LLAMA_NEXT_VULKAN_SERVER": "/n/vulkan/llama-server",
                                  "FIREMINE_LLAMA_NEXT_HIP_SERVER": "/n/hip/llama-server",
                                  "FIREMINE_LLAMA_FM_VULKAN_SERVER": "/f/vulkan/llama-server",
                                  "FIREMINE_LLAMA_FM_HIP_SERVER": "/f/hip/llama-server"},
                             file_path=os.path.join(self.dir, "none.json"))
        self.assertEqual([loaded["llama"][name]["server_bin"] for name in engines.WRITTEN], ["/f/vulkan/llama-server", "/f/hip/llama-server"])
        self.assertEqual(loaded["llama"]["llama-next-vulkan"]["server_bin"], "/n/vulkan/llama-server")
        self.assertEqual(loaded["llama"]["llama-next-hip"]["server_bin"], "/n/hip/llama-server")
        self.assertNotEqual(loaded["llama"]["llama-vulkan"]["server_bin"], "/n/vulkan/llama-server")  # the other pair is not touched
        self.assertEqual(loaded["llama"]["llama-next-hip"]["defer_to"], ["llama-vulkan", "llama-hip"])  # and the rest of the entry stays

    def test_from_config_builds_one_adapter_per_engine(self):
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        with mock.patch.object(engines.hardware, "gpus", return_value=fixtures.fake_hardware()["gpus"]):
            adapters = engines.from_config(config.load(file_path=os.path.join(self.dir, "none.json")))
            launches = {name: adapters[name].build_launch(model, {}, 18111) for name in self.BACKENDS}
        self.assertEqual([name for name in adapters if name in self.BACKENDS], list(self.BACKENDS))
        self.assertEqual({name: adapters[name].port_base for name in self.BACKENDS},
                         {"llama-vulkan": 18110, "llama-hip": 18120, "llama-next-vulkan": 18170, "llama-next-hip": 18180, "llama-fm-vulkan": 18200, "llama-fm-hip": 18210})
        self.assertEqual({name: (adapters[name].kv_type, adapters[name].patched, adapters[name].defer_to, adapters[name].moe_cache)
                          for name in self.BACKENDS},
                         {"llama-vulkan": ("f16", True, (), False), "llama-hip": ("f16", True, (), False),
                          "llama-next-vulkan": ("q4_0", False, ("llama-vulkan", "llama-hip"), True),
                          "llama-next-hip": ("q4_0", False, ("llama-vulkan", "llama-hip"), True),
                          "llama-fm-vulkan": ("q4_0", False, (), True), "llama-fm-hip": ("q4_0", False, (), True)})
        # the backend, not the name, decides what the environment of the launch holds: the Vulkan builds see the launcher's GPU only
        # (the integrated GPU was Vulkan0 after a reboot), the HIP builds do not go through Mesa
        for name, backend in self.BACKENDS.items():
            env_set = launches[name].env_set
            self.assertEqual("DRI_PRIME" in env_set, backend == "vulkan", name)
            self.assertEqual("GGML_VK_ALLOW_GRAPHICS_QUEUE" in env_set, backend == "vulkan", name)
            self.assertEqual("--device" in launches[name].argv, backend == "vulkan", name)
        self.assertEqual(launches["llama-next-vulkan"].env_set["DRI_PRIME"], "pci-0000_03_00_0!")
        self.assertEqual(launches["llama-next-vulkan"].argv[-2:], ["--device", "Vulkan0"])
        # the new pair's K/V cache is q4_0 by default, as the user's file has it for the pinned pair
        argv = launches["llama-next-hip"].argv
        self.assertEqual(argv[argv.index("-fa"):argv.index("-fa") + 6], ["-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0"])
        self.assertEqual(adapters["llama-next-hip"].kv_bytes_for(model["descriptor"]), 0.5625)

    def test_a_build_lists_the_architectures_it_reads_beside_its_bin_directory(self):
        server = self.build_dir(names=["llama", "nemochonk", "qwen35"])
        adapter = LlamaAdapter("llama-next-vulkan", server)
        self.assertEqual(adapter.architectures(), frozenset({"llama", "nemochonk", "qwen35"}))
        # blank lines and the spaces around a name are no names
        server = self.build_dir("hip", root=os.path.join(self.dir, "other"), names=["llama", "", "  qwen35  "])
        self.assertEqual(LlamaAdapter("llama-next-hip", server).architectures(), frozenset({"llama", "qwen35"}))

    def test_a_build_without_a_list_is_unknown_not_empty(self):
        self.assertIsNone(LlamaAdapter("llama-vulkan", self.build_dir()).architectures())  # a build made before the list existed
        self.assertIsNone(LlamaAdapter("llama-vulkan", os.path.join(self.dir, "nowhere", "bin", "llama-server")).architectures())
        for names in ([], ["", "  "]):  # a file that names nothing tells nothing about what the build reads
            server = self.build_dir("hip", root=os.path.join(self.dir, "blank"), names=names)
            self.assertIsNone(LlamaAdapter("llama-hip", server).architectures(), names)
        os.mkdir(os.path.join(self.dir, "vulkan", "architectures.txt"))  # a path that cannot be read as a file
        self.assertIsNone(LlamaAdapter("llama-vulkan", os.path.join(self.dir, "vulkan", "bin", "llama-server")).architectures())

    def test_a_build_says_which_architectures_draft_among_a_list(self):
        server = self.build_dir(names=["llama", "qwen35"])
        path = os.path.join(self.dir, "vulkan", "draft-vocabulary.txt")
        self.assertIsNone(LlamaAdapter("llama-vulkan", server).draft_architectures())  # a build made before the file existed: not known
        for text, names in (("qwen35\nqwen35moe\n", {"qwen35", "qwen35moe"}), ("\n", set())):  # a file that names nothing is an answer: none does
            with open(path, "w") as stream:
                stream.write(text)
            self.assertEqual(LlamaAdapter("llama-vulkan", server).draft_architectures(), frozenset(names))
            self.assertEqual(LlamaAdapter("llama-next-vulkan", server, patched=False).draft_architectures(), frozenset())  # the list is a patch of firemine's
        self.assertIsNone(LlamaAdapter("llama-vulkan", "llama-server").draft_architectures())  # found on PATH

    def test_the_list_is_read_again_when_the_file_changes(self):
        server = self.build_dir(names=["llama"])
        adapter = LlamaAdapter("llama-vulkan", server)
        path = os.path.join(self.dir, "vulkan", "architectures.txt")
        self.assertEqual(adapter.architectures(), frozenset({"llama"}))
        # the file's time and size are the key: with both the same, the answer stays the one that was read, which shows that it is cached
        before = os.stat(path)
        with open(path, "w") as stream:  # the same size, other content
            stream.write("llamb\n")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(adapter.architectures(), frozenset({"llama"}))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10 ** 9))  # same size, later time
        self.assertEqual(adapter.architectures(), frozenset({"llamb"}))
        with open(path, "w") as stream:  # later size
            stream.write("llamb\nqwen35\n")
        self.assertEqual(adapter.architectures(), frozenset({"llamb", "qwen35"}))
        os.remove(path)
        self.assertIsNone(adapter.architectures())  # the file is gone: unknown again

    def test_an_unpatched_build_refuses_the_options_only_firemines_patches_honour(self):
        for name in (*fixtures.NEXT_LLAMA, *fixtures.WRITTEN_LLAMA):
            adapter = LlamaAdapter(name, "/bin/llama-server", patched=False)
            for bad in ({"draft_vocab": "/lists/v.txt"}, {"expert_readahead": True}, {"short_ubatch": "2048:131072"}):
                with self.assertRaises(ValueError, msg=(name, bad)) as raised:
                    adapter.check_options(bad)
                self.assertIn("firemine's patched build", str(raised.exception))
                self.assertIn(name, str(raised.exception))
            # an option that asks for nothing is no request for the patch, and every other option is as ever
            self.assertEqual(adapter.check_options({"draft_vocab": None, "expert_readahead": None}), {})
            self.assertEqual(adapter.check_options({"expert_readahead": False}), {"expert_readahead": False})
            options = {"max_context": 4096, "ubatch": 256, "no_repack": True, "spec": 1, "drafter": "mtp", "cpu_moe_layers": 3}
            self.assertEqual(adapter.check_options(options), options)
        patched = LlamaAdapter("llama-vulkan", "/bin/llama-server")  # the pinned pair is patched, and says so by default
        self.assertTrue(patched.patched)
        self.assertEqual(patched.check_options({"draft_vocab": "/l.txt", "expert_readahead": True}),
                         {"draft_vocab": "/l.txt", "expert_readahead": True})

    def test_patched_is_true_or_false(self):
        self.assertIs(LlamaAdapter("llama-next-vulkan", "/bin/llama-server", patched=False).patched, False)
        self.assertIs(LlamaAdapter("llama-vulkan", "/bin/llama-server", patched=True).patched, True)
        # a config file that spells it as a string, a number or null must not turn the build without patches into one with them
        for bad in ("false", "true", "", 0, 1, None, [False]):
            with self.assertRaisesRegex(ValueError, "llama-next-vulkan patched must be true or false", msg=bad):
                LlamaAdapter("llama-next-vulkan", "/bin/llama-server", patched=bad)

    def test_moe_cache_is_true_or_false(self):
        self.assertIs(LlamaAdapter("llama-next-hip", "/bin/llama-server", moe_cache=True).moe_cache, True)
        self.assertIs(LlamaAdapter("llama-hip", "/bin/llama-server").moe_cache, False)
        # a config file that spells it as a string, a number or null must not give a build a cache that its launch would not have
        for bad in ("false", "true", "", 0, 1, None, [True]):
            with self.assertRaisesRegex(ValueError, "llama-next-hip moe_cache must be true or false", msg=bad):
                LlamaAdapter("llama-next-hip", "/bin/llama-server", moe_cache=bad)

    def test_defer_to_names_other_llama_engines(self):
        adapter = LlamaAdapter("llama-next-vulkan", "/bin/llama-server", defer_to=["llama-vulkan", "llama-hip"])
        self.assertEqual(adapter.defer_to, ("llama-vulkan", "llama-hip"))
        self.assertEqual(LlamaAdapter("llama-vulkan", "/bin/llama-server").defer_to, ())
        for bad in (["strata"], ["llama-next-vulkan"], "llama-vulkan", [1]):
            with self.assertRaises(ValueError, msg=bad):
                LlamaAdapter("llama-next-vulkan", "/bin/llama-server", defer_to=bad)


class LlamaRowTest(Case):
    def evaluate(self, path, **hardware):
        return matrix.evaluate(classify.classify(path), fixtures.fake_hardware(**hardware), ALL_BUILT)

    def test_model_that_fits_runs_whole_on_the_gpu(self):
        # both llama.cpp builds read the architecture `llama`: the second pair defers to the first, and only the first is calibrated
        decision = matrix.evaluate(classify.classify(gguf_model(self.dir, **{"llama.nextn_predict_layers": 1})), fixtures.fake_hardware(),
                                   ALL_BUILT, options={"llama_builds": fixtures.llama_builds()})
        row = decision["engines"]["llama-vulkan"]
        self.assertTrue(row["runnable"], row)
        self.assertEqual(row["config"], {"max_context": 32768, "gpu_layers": None, "cpu_moe_layers": None, "ubatch": None,
                                         "drafter": "mtp", "spec": 1, "draft_vocab": None})  # no list for this model's tokenizer
        self.assertIsNone(row["estimate"])
        self.assertEqual(decision["calibration"], {"needed": True, "pending": ["llama-vulkan", "llama-hip"]})

    def test_mtp_draft_vocabulary_by_tokenizer(self):
        geometry = {"llama.attention.head_count_kv": 2, "llama.attention.key_length": 256,
                    "llama.context_length": 262144, "llama.nextn_predict_layers": 1,
                    "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35",
                    "tokenizer.ggml.tokens": ["t%d" % i for i in range(1000)]}
        path = fixtures.write_gguf(os.path.join(self.dir, "mtp.gguf"),
                                   {"general.architecture": "llama", "llama.block_count": 2, **geometry},
                                   [("token_embd.weight", (64, 1000), "Q8_0"), ("output.weight", (4096, 1000), "Q8_0")])
        descriptor = classify.classify(path)
        lists = os.path.join(self.dir, "mtp_vocab")
        os.makedirs(lists)
        with mock.patch.object(matrix, "MTP_VOCAB_DIR", lists):
            self.assertIsNone(matrix.mtp_draft_vocab(descriptor))  # no list for gpt2-qwen35-1000
            row = self.evaluate(path)["engines"]["llama-vulkan"]
            self.assertIsNone(row["config"]["draft_vocab"])
            # a list of 960 ids: 960 rows of 4352 bytes (4096 values of Q8_0) on the GPU, 680 tokens at 6144 bytes a token: 4096 of K/V, and
            # the mask of 512 rows, 1024, in the target's context and in the head's
            with open(os.path.join(lists, "gpt2-qwen35-1000.txt"), "w") as stream:
                stream.write("\n".join(str(i) for i in range(960)) + "\n")
            vocab = matrix.mtp_draft_vocab(descriptor)
            self.assertEqual(vocab, {"path": os.path.join(lists, "gpt2-qwen35-1000.txt"), "ids": 960, "bytes": 960 * 4352})
            costs = matrix.constants()
            reserve = costs["vram_runtime_reserve_mib"] + costs["llama_workspace_mib"]
            vram_mib = reserve + (descriptor["bytes"]["weights"] + 40000 * 6144) // (1 << 20) + 1
            row = self.evaluate(path, vram_mib=vram_mib)["engines"]["llama-vulkan"]
            self.assertEqual(row["config"]["draft_vocab"], vocab["path"])
            self.assertEqual(row["config"]["max_context"], 38912)  # 39320 tokens, where the file without the list has room for 40000: 1024 less, floored
            os.remove(vocab["path"])
            row = self.evaluate(path, vram_mib=vram_mib)["engines"]["llama-vulkan"]
            self.assertEqual(row["config"]["max_context"], 39936)

    def test_context_grows_when_model_and_kv_cache_fit(self):
        geometry = {"llama.attention.head_count_kv": 2, "llama.attention.key_length": 256,
                    "llama.context_length": 262144}
        path = gguf_model(self.dir, **geometry)
        self.assertEqual(self.evaluate(path)["engines"]["llama-hip"]["config"]["max_context"], 65536)  # the cap
        # 2 layers x 2 (K, V) x 2 heads x 256 x 2 bytes = 4096 bytes a token, and the mask of 512 rows, 1024; room for 40000 tokens and no more
        costs = matrix.constants()
        weights = classify.classify(path)["bytes"]["weights"]
        # llama-hip also leaves the VRAM its runtime takes beyond Vulkan's, and its compute buffers grow faster in every context, an indexer or none
        # (1900 bytes a token: huihui's Qwen3.5-4B had no indexer and took 1429 MiB more on HIP than on Vulkan at 262144 tokens); one context here, no MTP head
        reserve = costs["vram_runtime_reserve_mib"] + costs["llama_workspace_mib"] + costs["llama_hip_workspace_mib"]
        hip = costs["llama_hip_compute_bytes_per_token"]
        vram_mib = reserve + (weights + 40000 * (4096 + 1024 + hip)) // (1 << 20) + 1
        row = self.evaluate(path, vram_mib=vram_mib)["engines"]["llama-hip"]
        self.assertEqual(row["config"]["max_context"], 39936)  # floor to 1024
        self.assertLess(self.evaluate(path, vram_mib=reserve + (weights + 40000 * (4096 + 1024)) // (1 << 20) + 1)["engines"]["llama-hip"]["config"]["max_context"], 39936)  # not by Vulkan's
        quantized = matrix.evaluate(classify.classify(path), fixtures.fake_hardware(vram_mib=vram_mib), ALL_BUILT,
                                    options={"llama_kv_bytes": {"llama-hip": 0.5625}})
        self.assertEqual(quantized["engines"]["llama-hip"]["config"]["max_context"], 65536)  # 4-bit rows: the cap
        hybrid = gguf_model(self.dir, "hybrid.gguf", **geometry, **{"llama.full_attention_interval": 2})
        row = self.evaluate(hybrid, vram_mib=vram_mib)["engines"]["llama-hip"]
        self.assertEqual(row["config"]["max_context"], (40000 * (4096 + 1024 + hip)) // (2048 + 1024 + hip) // 1024 * 1024)  # one attention layer of two: half the K/V rows, the compute terms whole
        vulkan = self.evaluate(hybrid, vram_mib=vram_mib - costs["llama_hip_workspace_mib"])["engines"]["llama-vulkan"]
        self.assertEqual(vulkan["config"]["max_context"], 65536)  # and Vulkan, with no such term, the cap

    def test_moe_larger_than_vram_keeps_experts_in_ram(self):
        path = fixtures.qwen4exp_gguf(self.dir)
        descriptor = classify.classify(path)
        experts, weights = descriptor["bytes"]["experts"], descriptor["bytes"]["weights"]
        tables = descriptor["bytes"]["host_only"]  # the per-layer token embeddings stay on the CPU
        embd = descriptor["bytes"]["token_embd"]  # and so does the input embedding matrix
        self.assertGreater(tables, 0)
        self.assertGreater(embd, 0)
        # the context comes first: 65536 tokens (the cap) of K/V rows, 48 layers x 2 x 2 heads x 256 values x 2 bytes = 98304 bytes a
        # token, are in VRAM before any expert is
        costs = matrix.constants()
        # in each of the model's contexts (two with an MTP head), indexer or none: the mask of 512 rows, 1024 bytes a token, and llama-hip's faster growth, 1900
        context = 65536 * (98304 + (1024 + costs["llama_hip_compute_bytes_per_token"]) * (2 if descriptor["mtp"] else 1))
        # usable VRAM = total - runtime reserve - workspace - llama-hip's own (no display); room for a quarter of the experts beside the context
        reserve = costs["vram_runtime_reserve_mib"] + costs["llama_workspace_mib"] + costs["llama_hip_workspace_mib"]
        vram_mib = reserve + (weights - tables - embd - experts + experts // 4 + context) // (1 << 20) + 1
        decision = matrix.evaluate(descriptor, fixtures.fake_hardware(vram_mib=vram_mib), ALL_BUILT)
        upstream = decision["engines"]["llama-hip"]
        self.assertEqual(upstream["config"]["cpu_moe_layers"], 36)  # 12 of 48 layers keep their experts in VRAM
        self.assertEqual(upstream["config"]["max_context"], 65536)  # not the 32768 that fits without offloading
        self.assertIsNone(upstream["config"]["ubatch"])  # no indexer: no -ub is chosen
        self.assertIn("host_weights", [w["code"] for w in upstream["warnings"]])
        # the experts on the host beyond the RAM (1024 MiB less what the system keeps) are mapped from the file: the row runs, disk backed
        short = matrix.evaluate(descriptor, fixtures.fake_hardware(vram_mib=vram_mib, ram_available_mib=1024), ALL_BUILT)["engines"]["llama-hip"]
        self.assertEqual([g["code"] for g in short["gates"] if not g["ok"]], [])
        self.assertIn("disk_backed", [w["code"] for w in short["warnings"]])
        self.assertEqual((short["config"]["cpu_moe_layers"], short["config"]["no_repack"]), (36, True))
        self.assertIs(short["config"]["expert_readahead"], True)
        # a card that does not hold the dense part and the context with every expert on the host is no start, whatever the disk
        tiny = matrix.evaluate(descriptor, fixtures.fake_hardware(vram_mib=reserve + 200, ram_available_mib=1024), ALL_BUILT)["engines"]["llama-hip"]
        self.assertEqual([g["code"] for g in tiny["gates"] if not g["ok"]], ["memory"])
        self.assertNotIn("no_repack", tiny["config"])
        self.assertNotIn("expert_readahead", tiny["config"])
        # the RAM holds them: no map to read ahead, so no hint
        self.assertNotIn("expert_readahead", upstream["config"])

    def test_model_whose_experts_exceed_the_ram_starts_with_no_repack(self):
        descriptor = classify.classify(fixtures.deepseek41_gguf(self.dir))
        b = descriptor["bytes"]
        # a card for the dense weights, one layer of experts and 524288 tokens (5932 bytes each at q4_0: 900 of K/V, 5032 of compute
        # buffers), 512 MiB of runtime and a 2048 MiB workspace; 400 MiB of RAM less the 8 GiB the system keeps is no RAM room at all
        dense = b["weights"] - b["host_only"] - b["token_embd"] - b["experts"]
        vram_mib = 2560 + (dense + b["experts"] // 40 + 524288 * 5932) // (1 << 20) + 4
        hardware = fixtures.fake_hardware(vram_mib=vram_mib, ram_available_mib=8192 + 400)
        measured = {"kv_bytes": 18 / 32, "ubatch": 512, "experts_on_host": True, "context": 524288, "steps": [[1024, 270336], [2048, 131072]]}
        decision = matrix.evaluate(descriptor, hardware, ALL_BUILT, options={"constants": {"context_cap_tokens": 524288}, "llama_steps": {"llama-vulkan": [measured]},
                                                                         "llama_kv_bytes": {"llama-vulkan": 18 / 32}})
        row = decision["engines"]["llama-vulkan"]
        self.assertTrue(row["runnable"], row["gates"])
        self.assertEqual((row["config"]["cpu_moe_layers"], row["config"]["no_repack"]), (39, True))
        self.assertEqual([w["code"] for w in row["warnings"]], ["host_weights", "disk_backed", "lazy_table"])
        adapter = helpers.llama_adapter(self.dir)
        spec = adapter.build_launch({"id": descriptor["id"], "path": descriptor["path"], "descriptor": descriptor}, row["config"], 18111)
        argv = spec.argv
        self.assertEqual(argv[argv.index("-c"):argv.index("-c") + 5], ["-c", "524288", "--n-cpu-moe", "39", "-nr"])
        self.assertNotIn("-ub", argv)
        self.assertIs(row["config"]["expert_readahead"], True)
        # the row's start reads the used experts ahead, and its prompts in the larger steps that were measured for it while the context in use is short
        self.assertEqual(spec.env_set, {"GGML_CPU_MOE_WILLNEED": "1", "LLAMA_UBATCH_SHORT": "1024:270336,2048:131072"})

    def test_recorded_failure_removes_the_engine(self):
        descriptor = classify.classify(gguf_model(self.dir))
        decision = matrix.evaluate(descriptor, fixtures.fake_hardware(), ALL_BUILT,
                                   options={"calibration_failures": {"llama-vulkan": "exited with code 1"},
                                            "llama_builds": fixtures.llama_builds()})
        row = decision["engines"]["llama-vulkan"]
        self.assertFalse(row["eligible"])
        self.assertIn("exited with code 1", row["gates"][-1]["message"])
        self.assertEqual((decision["choice"], decision["basis"]), ("llama-hip", "only-eligible"))
        self.assertFalse(decision["calibration"]["needed"])


class KvTypeOfAModelTest(Case):
    """The K/V type is a model's and not an engine's (`LlamaAdapter.kv_type_for`). The user's configuration has q4_0 for the llama.cpp engines, and llama.cpp makes no context when the block of a
    quantized type, 32 values, does not divide a K or V head (`K cache type q4_0 with block size 32 does not divide n_embd_head_k=80`): the row said that such a model runs, and its start failed."""

    ENGINES = fixtures.PINNED_LLAMA + fixtures.NEXT_LLAMA
    CARDS = {"vulkan": 3328, "hip": 4464}  # MiB: beside the reserve, the compute buffers and a file of a few kilobytes, the context has 768 and 938 MiB

    def setUp(self):
        super().setUp()
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"), "port": 0}, env={}, file_path=os.path.join(self.dir, "none.json"))
        self.supervisor = supervisor.Supervisor(self.cfg["state_dir"], helpers.patient(20), 2, 0.05)
        self.hardware = fixtures.fake_hardware()
        self.apps = {kv_type: self.launcher(kv_type) for kv_type in ("q4_0", "f16")}

    def tearDown(self):
        self.supervisor.shutdown()
        super().tearDown()

    def launcher(self, kv_type):
        """A launcher whose four llama.cpp engines are configured with `kv_type`."""
        adapters = {name: LlamaAdapter(name, fixtures.engine_wrapper(self.dir, name, "llama"), kv_type=kv_type, patched=name in fixtures.PINNED_LLAMA, moe_cache=name in fixtures.NEXT_LLAMA,
                                       port_base=ports.port_base(name)) for name in self.ENGINES}
        for adapter in adapters.values():
            adapter.architectures = lambda: frozenset({"llama"})
        return httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]), self.supervisor, adapters, lambda: self.hardware)

    def entry(self, path):
        return self.apps["q4_0"].registry.get(self.apps["q4_0"].register(path, {})["id"])

    def model(self, **header):
        """The registry's entry of a GGUF of a few kilobytes: 2 layers, 32 heads, a long trained context, and the keys of `header`."""
        keys = {"block_count": 2, "attention.head_count": 32, "context_length": 262144, **header}
        return self.entry(gguf_model(self.dir, "%d.gguf" % len(os.listdir(self.dir)), **{"llama." + key: value for key, value in keys.items()}))

    def starts(self, entry, kv_type="q4_0", context=None):
        """{engine: (its row, the arguments that a start with the row's options gives llama-server)}, each on the card of its backend."""
        app, found = self.apps[kv_type], {}
        for name in self.ENGINES:
            row = app.decide(entry["descriptor"], fixtures.fake_hardware(vram_mib=self.CARDS[engines.FLAVOURS[name]]), context)["engines"][name]
            found[name] = row, app.adapters[name].build_launch(entry, row["config"], 18111).argv[1:]
        return found

    def test_nothing_changes_for_a_model_whose_heads_the_block_divides(self):
        """The whole command line and the matrix's figures as they were on 2026-12-22, before the type was a model's: for heads of 128 values that the header names, with an MTP head, and for heads
        that it leaves to llama.cpp (4096 values over 32 heads), whose context the matrix sizes by nothing."""
        named = self.model(**{"block_count": 3, "embedding_length": 4096, "attention.head_count_kv": 32, "attention.key_length": 128, "attention.value_length": 128, "nextn_predict_layers": 1})
        silent = self.model(**{"block_count": 3, "embedding_length": 4096, "attention.head_count_kv": 32})
        sized = {"vulkan": {"vram_bytes": 2943945120, "fixed_bytes": 2147551648, "context_bytes_per_token": 15872.0, "context": 50176, "from": "formula"},
                 "hip": {"vram_bytes": 4126345632, "fixed_bytes": 3159427488, "context_bytes_per_token": 19672.0, "context": 49152, "from": "formula"}}
        for title, entry, drafts, arguments in (("named", named, {"drafter": "mtp", "spec": 1}, ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "-ctkd", "q4_0", "-ctvd", "q4_0"]),
                                                ("silent", silent, {"drafter": None, "spec": None}, [])):
            for name, (row, argv) in self.starts(entry).items():
                with self.subTest(head=title, engine=name):
                    peak = 151 << 20 if name == "llama-vulkan" else 0  # what a request adds was measured on that build alone
                    vram = {**sized[engines.FLAVOURS[name]], "peak_bytes": peak} if entry is named else None
                    context = vram["context"] if vram else 32768
                    self.assertEqual((row["runnable"], row["warnings"], row["engine_vram"]), (True, [], vram))
                    self.assertEqual(row["config"], {"max_context": context, "gpu_layers": None, "cpu_moe_layers": None, "ubatch": None, "draft_vocab": None, **drafts})
                    self.assertEqual(argv, ["--model", entry["path"], "--host", "127.0.0.1", "--port", "18111", "--alias", entry["id"], "--offline", "-np", "1", "--jinja", "-ngl", "all",
                                            "-c", str(context), "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0"] + arguments)

    def test_a_model_whose_heads_the_block_does_not_divide_runs_with_an_f16_cache(self):
        """Hidden sizes of 2560, 2304, 1792, 1536 and 1280 over 32 heads. The row is the one of an engine that is configured with f16, so its context is what fits at 2 bytes a value, and the command
        line has no K/V type; the row alone says that q4_0 was left out, and why."""
        for head in (80, 72, 56, 48, 40):
            entry = self.model(embedding_length=32 * head)
            configured = self.starts(entry, "f16")
            for name, (row, argv) in self.starts(entry).items():
                with self.subTest(head=head, engine=name):
                    self.assertTrue(row["runnable"], row["gates"])
                    self.assertEqual({"-fa", "-ctk", "-ctv", "-ctkd", "-ctvd"} & set(argv), set())
                    same, same_argv = configured[name]
                    self.assertEqual((argv, row["config"], row["engine_vram"]), (same_argv, same["config"], same["engine_vram"]))
                    hip = matrix.constants()["llama_hip_compute_bytes_per_token"] if engines.FLAVOURS[name] == "hip" else 0
                    self.assertEqual(row["engine_vram"]["context_bytes_per_token"], 2 * 32 * (head + head) * 2 + 1024 + hip)  # layers x K/V heads x (K + V) x bytes, and the mask
                    self.assertEqual(row["warnings"], [{"code": "kv_f16_only", "params": {"kv_type": "q4_0"}, "message": "the K/V cache is f16 and not q4_0: llama.cpp packs a quantized K/V cache "
                                                        "in blocks of 32 values, and a head of this model has %d" % head}])
                    self.assertEqual(same["warnings"], [])  # its user asked for f16

    def test_a_context_that_is_asked_for_is_not_refused_for_the_type(self):
        entry = self.model(**{"embedding_length": 2560, "nextn_predict_layers": 1})
        for name, (row, argv) in self.starts(entry, context=16384).items():
            with self.subTest(engine=name):
                self.assertEqual((row["runnable"], row["config"]["max_context"], [warning["code"] for warning in row["warnings"]]), (True, 16384, ["kv_f16_only"]))
                self.assertEqual(argv[argv.index("-c"):], ["-c", "16384", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"])  # the MTP head's context has the type of the model's
        self.hardware = fixtures.fake_hardware(vram_mib=self.CARDS["vulkan"])
        status = self.apps["q4_0"].start_engine(entry["id"], "llama-vulkan", {"max_context": 16384})
        self.assertTrue(helpers.wait_until(lambda: self.supervisor.status()["state"] == "ready"))
        self.assertEqual(status["argv"][status["argv"].index("-c"):], ["-c", "16384", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"])

    def test_every_row_that_llama_cpp_stores_in_the_type_decides(self):
        """The K head and the V head of the whole cache and of a sliding window (llama.cpp refuses each), and the key of an indexer, whose rows it stores in the same type and does not check."""
        even = {"embedding_length": 4096, "attention.key_length": 128, "attention.value_length": 128}
        for key, size in (("attention.key_length", 80), ("attention.value_length", 72), ("attention.key_length_swa", 48), ("attention.value_length_swa", 40), ("attention.indexer.key_length", 56)):
            for values, given in ((size, "f16"), (64, None)):  # None: the configured type
                descriptor = self.model(**{**even, key: values})["descriptor"]
                for kv_type in llama_module.KV_TYPES:
                    with self.subTest(key=key, values=values, kv_type=kv_type):
                        adapter = LlamaAdapter("llama-vulkan", "/nonexistent", kv_type=kv_type)
                        self.assertEqual(adapter.kv_type_for(descriptor), given or kv_type)
                        self.assertEqual(adapter.kv_bytes_for(descriptor), llama_module.KV_TYPES[given or kv_type])
        # a header with no attention heads (a recurrent model) has no such row, and llama.cpp reads none of these sizes from it
        descriptor = self.model(**{"attention.head_count": 0, "embedding_length": 2560, "attention.key_length": 80})["descriptor"]
        self.assertEqual(LlamaAdapter("llama-vulkan", "/nonexistent", kv_type="q4_0").kv_type_for(descriptor), "q4_0")


class AppCase(Case):
    """A launcher with two fake llama.cpp engines: llama-vulkan streams faster than llama-hip."""
    engines = (("llama-vulkan", "0.002"), ("llama-hip", "0.02"))

    def setUp(self):
        super().setUp()
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"),
                                "port": 0}, env={}, file_path=os.path.join(self.dir, "none.json"))
        self.supervisor = supervisor.Supervisor(self.cfg["state_dir"], helpers.patient(20), 2, 0.05)
        adapters = {name: helpers.llama_adapter(self.dir, "--fake-chunk-delay-s", delay, flavour=name) if delay else
                    helpers.llama_adapter(self.dir, "--fake-load-s", "30", "--fake-die-after-s", "0.2", flavour=name)
                    for name, delay in self.engines}
        self.app = httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]),
                             self.supervisor, adapters, fixtures.fake_hardware)
        self.app.log_stream = io.StringIO()  # the launcher's log lines of the loads are not the test's output
        self.app.calibrator.poll_s = 0.02
        self.model = self.app.register(gguf_model(self.dir), {})["id"]

    def tearDown(self):
        self.supervisor.shutdown()
        super().tearDown()

    def finished(self):
        self.assertTrue(helpers.wait_until(lambda: not self.app.calibrator.running(), timeout=60))
        return self.app.calibrator.job()


class CalibrationTest(AppCase):
    def test_measures_each_engine_once_and_starts_the_fastest(self):
        self.assertTrue(self.app.models()[0]["decision"]["calibration"]["needed"])
        self.app.calibrate(self.model, True, False)
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.calibrate(self.model, True, False)
        self.assertEqual(raised.exception.code, "calibration_running")
        job = self.finished()
        self.assertEqual((job["state"], job["choice"]), ("done", "llama-vulkan"), job)
        self.assertEqual([step["state"] for step in job["engines"]], ["measured", "measured"])
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)))
        self.assertEqual(self.supervisor.status()["engine"], "llama-vulkan")
        decision = self.app.models()[0]["decision"]
        self.assertEqual((decision["basis"], decision["calibration"]["needed"]), ("measured", False))
        self.assertEqual(len(self.app.benchdb.records()), 2)


class ContextRequestTest(Case):
    """A start option `max_context` other than the matrix's own: the row is made again for it (the -ub, the experts kept in RAM)."""

    PER = {512: 32856, 256: 30808, 128: 29784}  # bytes a context token costs at each -ub, f16 K/V rows (the fake engines' default)

    def setUp(self):
        super().setUp()
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"), "port": 0},
                               env={}, file_path=os.path.join(self.dir, "none.json"))
        self.supervisor = supervisor.Supervisor(self.cfg["state_dir"], helpers.patient(20), 2, 0.05)
        path = fixtures.qwen4_gguf(self.dir)
        d = classify.classify(path)
        b, costs = d["bytes"], matrix.constants()
        self.weights = b["weights"] - b["host_only"] - b["token_embd"]
        self.per_layer = b["experts_by_layer"][0]  # a trunk layer's experts: the 40 trunk layers are of one size, the MTP block (the 41st) is not
        self.assertEqual(b["experts_by_layer"][:40], [self.per_layer] * 40)
        reserve = costs["vram_runtime_reserve_mib"] + costs["llama_workspace_mib"]
        # a card that holds the default 65536 tokens whole at the default -ub, with 2 MiB to spare
        self.hardware = fixtures.fake_hardware(vram_mib=reserve + -(-(self.weights + 65536 * self.PER[512] + (2 << 20)) // (1 << 20)))
        self.app = httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]),
                             self.supervisor, {"llama-vulkan": helpers.llama_adapter(self.dir, "--fake-chunk-delay-s", "0.002")},
                             lambda: self.hardware)
        self.model = self.app.register(path, {})
        self.id = self.model["id"]

    def tearDown(self):
        self.supervisor.shutdown()
        super().tearDown()

    def argv(self, options):
        status = self.app.start_engine(self.id, "llama-vulkan", options)
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        argv = status["argv"]
        self.supervisor.stop(wait=True)
        return argv

    def value(self, argv, flag):
        return argv[argv.index(flag) + 1] if flag in argv else None

    def test_a_longer_context_gets_its_own_ubatch_and_experts_in_ram(self):
        self.assertEqual(self.model["decision"]["engines"]["llama-vulkan"]["config"]["ubatch"], 512)  # the default fits whole
        default = self.argv({})
        self.assertEqual((self.value(default, "-c"), self.value(default, "-ub"), self.value(default, "--n-cpu-moe")),
                         ("65536", "512", None))
        longer = self.argv({"max_context": 131072})
        # merged into the default's row this would have been -ub 512 and no experts in RAM: a card that holds 65536 tokens whole
        # overflowed at 131072. The row made for it: -ub 128, and the layers whose experts make room for the rest
        room = (self.hardware["gpus"][0]["vram_total_mib"] - 512 - 2048) * (1 << 20) - self.weights
        layers = -(-int(131072 * self.PER[128] - room) // int(self.per_layer))
        self.assertEqual((self.value(longer, "-c"), self.value(longer, "-ub"), self.value(longer, "--n-cpu-moe")),
                         ("131072", "128", str(layers)))
        self.assertGreater(layers, 0)
        shorter = self.argv({"max_context": 16384})
        self.assertEqual((self.value(shorter, "-c"), self.value(shorter, "-ub"), self.value(shorter, "--n-cpu-moe")),
                         ("16384", "512", None))

    def test_the_decision_for_a_context_is_the_matrix_s_own(self):
        decision = self.app.decide(self.model_descriptor(), self.hardware, 131072)
        row = decision["engines"]["llama-vulkan"]
        self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"]), (131072, 128))
        self.assertGreater(row["config"]["cpu_moe_layers"], 0)
        # without a context the decision is the default's, whatever an earlier one asked for
        self.assertEqual(self.app.decide(self.model_descriptor(), self.hardware)["engines"]["llama-vulkan"]["config"]["max_context"], 65536)

    def model_descriptor(self):
        return self.app.registry.get(self.id)["descriptor"]

    def test_a_context_the_card_cannot_hold_is_refused(self):
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(self.id, "llama-vulkan", {"max_context": 1 << 20})  # the trained length: 29 GB of K/V and compute buffers at -ub 128
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "bad_options"))
        self.assertIn("does not fit", raised.exception.message)
        self.assertIn("every expert in host RAM", raised.exception.message)
        self.assertEqual(self.supervisor.status()["state"], "stopped")  # nothing was started

    def test_a_context_past_the_trained_length_is_refused(self):
        # llama-server caps its slot at the model's trained length whatever -c says: the start would reserve the K/V of a context that it does not serve
        self.hardware = fixtures.fake_hardware(vram_mib=131072)  # a card that holds twice the trained length whole
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(self.id, "llama-vulkan", {"max_context": 2 << 20})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "bad_options"))
        self.assertEqual(raised.exception.message, "max_context 2097152 does not fit: 2097152 tokens are wanted and 1048576 is the most llama-vulkan serves here: the model's trained length")
        self.assertEqual(self.supervisor.status()["state"], "stopped")


class DrafterRequestTest(Case):
    """A start option `drafter`: llama.cpp's row is made again for it, a DFlash2 drafter is found by its header, and a drafter that cannot
    run is refused (`bad_options`) instead of starting with the other one."""

    def setUp(self):
        super().setUp()
        self.models = os.path.join(self.dir, "models")
        self.folder = os.path.join(self.models, "Qwen4-35B-A3B-GGUF")
        os.makedirs(self.folder)
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"), "port": 0},
                               env={}, file_path=os.path.join(self.dir, "none.json"))
        self.supervisor = supervisor.Supervisor(self.cfg["state_dir"], helpers.patient(20), 2, 0.05)
        # a build as build-llama.sh leaves it, whose list of architectures names the fixture's: a GGUF of it with no MTP head gets the
        # DFlash2 drafter that fits it by default, and only such a GGUF has its drafter looked for when none is asked for
        build = os.path.join(self.dir, "build", "vulkan")
        os.makedirs(os.path.join(build, "bin"))
        with open(os.path.join(build, "architectures.txt"), "w") as stream:
            stream.write("qwen4exp\n")
        wrapper = fixtures.engine_wrapper(os.path.join(build, "bin"), "llama-server", "llama", "--fake-chunk-delay-s", "0.002")
        self.adapter = LlamaAdapter("llama-vulkan", wrapper, kv_type="q4_0", models_dir=self.models, port_base=ports.port_base("llama-vulkan"))
        self.hardware = fixtures.fake_hardware(vram_mib=49152)  # the fixture's weights and a 65536-token context fit whole
        self.app = httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]),
                             self.supervisor, {"llama-vulkan": self.adapter}, lambda: self.hardware)
        self.model = self.app.register(fixtures.qwen4_gguf(self.folder), {})
        self.id = self.model["id"]

    def tearDown(self):
        self.supervisor.shutdown()
        super().tearDown()

    @staticmethod
    def picture(descriptor: dict) -> dict:
        """The descriptor with the `media` part of an image model, as `media.describe` writes one."""
        return {**descriptor, "media": {"engine": "comfyui", "label": "a picture model", "kind": "image", "family": "x", "files": {}, "problems": []}}

    def start(self, options):
        status = self.app.start_engine(self.id, "llama-vulkan", options)
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        self.supervisor.stop(wait=True)
        return status["argv"]

    def refused(self, options):
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(self.id, "llama-vulkan", options)
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "bad_options"))
        self.assertEqual(self.supervisor.status()["state"], "stopped")  # nothing was started
        return raised.exception.message

    def test_the_mtp_head_is_what_a_start_without_the_option_gets(self):
        drafter = fixtures.dflash2_gguf(self.folder)  # a drafter that fits is there, and not used
        for options in ({}, {"drafter": "mtp"}):
            argv = self.start(options)
            self.assertEqual(argv[argv.index("--spec-type"):],
                             ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "-ctkd", "q4_0", "-ctvd", "q4_0"])
            self.assertNotIn(drafter, argv)

    def test_dflash2_starts_with_the_drafter_found_beside_the_model(self):
        self.refused({"drafter": "dflash2"})  # none yet
        drafter = fixtures.dflash2_gguf(self.folder, "any-name.gguf")
        argv = self.start({"drafter": "dflash2"})
        self.assertEqual(argv[argv.index("--spec-type"):],
                         ["--spec-type", "draft-dflash2", "-md", drafter, "-ngld", "all", "--spec-draft-n-max", "3"])
        # the row that was made for it: the drafter's own memory and draft length, the context kept
        row = self.app.decide(self.app.registry.get(self.id)["descriptor"], self.hardware, None, "dflash2")["engines"]["llama-vulkan"]
        self.assertEqual((row["config"]["drafter"], row["config"]["spec"], row["config"]["draft_vocab"]), ("dflash2", 3, None))
        self.assertEqual(self.start({"drafter": "dflash2", "spec": 2, "max_context": 16384})[-1], "2")  # the options still override
        # in the models directory, in a folder of its own, as the user keeps it
        os.remove(drafter)
        self.refused({"drafter": "dflash2"})
        os.makedirs(os.path.join(self.models, "DFlash2"))
        elsewhere = fixtures.dflash2_gguf(os.path.join(self.models, "DFlash2"), "drafter.gguf")
        argv = self.start({"drafter": "dflash2"})
        self.assertEqual(argv[argv.index("-md") + 1], elsewhere)

    def test_a_drafter_that_cannot_run_is_refused_and_says_why(self):
        message = self.refused({"drafter": "dflash2"})
        self.assertIn("drafter dflash2 cannot run: no DFlash2 drafter fits this model", message)
        fixtures.dflash2_gguf(self.folder, "wrong-tokenizer.gguf", **{"tokenizer.ggml.pre": "qwen35"})
        fixtures.dflash2_gguf(self.folder, "wrong-size.gguf", **{"dflash.embedding_length": 2560})
        self.assertIn("no DFlash2 drafter fits", self.refused({"drafter": "dflash2"}))
        fixtures.dflash2_gguf(self.folder, "a.gguf")
        fixtures.dflash2_gguf(self.folder, "b.gguf")
        self.assertIn("several DFlash2 drafters fit this model", self.refused({"drafter": "dflash2"}))

    def test_bad_values_and_combinations(self):
        for bad in ({"drafter": "eagle"}, {"drafter": ""}, {"drafter": 3}, {"drafter": "off"}):
            self.refused(bad)
        fixtures.dflash2_gguf(self.folder)
        self.assertIn("draft_vocab", self.refused({"drafter": "dflash2", "draft_vocab": "/lists/v.txt"}))
        # asking for the MTP head of a file that has none
        headless = self.app.register(fixtures.qwen4_gguf(self.folder, stem="headless", **{"qwen4exp.nextn_predict_layers": None}), {})
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(headless["id"], "llama-vulkan", {"drafter": "mtp"})
        self.assertEqual((raised.exception.code, "MTP head" in raised.exception.message), ("bad_options", True))
        self.assertEqual(self.supervisor.status()["state"], "stopped")

    def test_the_drafter_files_are_looked_for_when_one_is_asked_for_or_is_the_default(self):
        looked = []
        original = self.adapter.draft_model
        self.adapter.draft_model = lambda descriptor, kind=None: looked.append(descriptor["id"]) or original(descriptor, kind)
        self.app.models()
        self.app.decide(self.app.registry.get(self.id)["descriptor"], self.hardware, 65536)
        self.start({})
        self.assertEqual(looked, [])  # a GGUF with an MTP head: listing the models, deciding and starting by default read no other file
        self.refused({"drafter": "dflash2"})
        self.assertEqual(looked[0], self.id)
        # a GGUF with no MTP head, of an architecture the build lists: the drafter is its default, looked for at each decision
        headless = self.app.register(fixtures.qwen4_gguf(self.folder, stem="headless", **{"qwen4exp.nextn_predict_layers": None}), {})
        del looked[:]
        self.app.decide(self.app.registry.get(headless["id"])["descriptor"], self.hardware)
        self.assertEqual(looked, [headless["id"]])
        # an architecture that no build lists (this one lists qwen4exp only) is not looked for, nor is an image or a video model. The engine of the architectures that
        # overgear writes, which has no list before its first build, is no build that may read it
        self.app.adapters["llama-fm-vulkan"] = LlamaAdapter("llama-fm-vulkan", os.path.join(self.dir, "not-built", "bin", "llama-server"), patched=False)
        self.assertIsNone(self.app.adapters["llama-fm-vulkan"].architectures())
        del looked[:]
        self.app.decide({**self.app.registry.get(headless["id"])["descriptor"], "arch": "stand-in-arch"}, self.hardware)
        self.app.decide(self.picture(self.app.registry.get(headless["id"])["descriptor"]), self.hardware)
        self.assertEqual(looked, [])

    def test_a_build_with_no_list_of_architectures_looks_for_the_drafter_too(self):
        # the matrix runs a model on a build that lists nothing (`architecture_unchecked`): a GGUF with no head that fits a drafter drafts with it there as well, and
        # not at half speed with no word (a build made before architectures.txt existed, or a llama-server found on PATH)
        os.remove(os.path.join(self.dir, "build", "vulkan", "architectures.txt"))
        self.assertIsNone(self.adapter.architectures())
        headless = self.app.register(fixtures.qwen4_gguf(self.folder, stem="headless", **{"qwen4exp.nextn_predict_layers": None}), {})
        self.id = headless["id"]
        drafter = fixtures.dflash2_gguf(self.folder, "any-name.gguf")
        argv = self.start({})
        self.assertEqual(argv[argv.index("--spec-type"):],
                         ["--spec-type", "draft-dflash2", "-md", drafter, "-ngld", "all", "--spec-draft-n-max", "3"])
        looked = []
        self.adapter.draft_model = lambda descriptor, kind=None: looked.append(descriptor["id"]) or (None, "none")
        self.app.decide(self.picture(self.app.registry.get(headless["id"])["descriptor"]), self.hardware)
        self.assertEqual(looked, [])  # an image or a video model has no drafter, whatever the list says

    def test_several_drafters_that_fit_refuse_the_default_start_of_a_model_with_no_head(self):
        # nothing is asked for and two files fit in the same place (`fetch` puts a second published quantization in a folder of the models directory): the start is
        # refused and the message names both, as for a start that asks for the drafter, and the row says it. It did not: the model started with no drafts, half as fast
        headless = self.app.register(fixtures.qwen4_gguf(self.folder, stem="headless", **{"qwen4exp.nextn_predict_layers": None}), {})
        self.id = headless["id"]
        first, second = fixtures.dflash2_gguf(self.folder, "a.gguf"), fixtures.dflash2_gguf(self.folder, "b.gguf")
        message = self.refused({})
        self.assertIn("the default drafter cannot run: several DFlash2 drafters fit this model", message)
        self.assertTrue(first in message and second in message)
        row = self.app.decide(self.app.registry.get(self.id)["descriptor"], self.hardware)["engines"]["llama-vulkan"]
        self.assertIsNone(row["config"]["drafter"])
        self.assertIn("drafter_unavailable", [w["code"] for w in row["warnings"]])
        os.remove(second)  # one is left: the default
        self.assertIn("draft-dflash2", self.start({}))
        spark = fixtures.dspark_gguf(self.folder)  # a DSpark one is no better than it: neither is chosen, and a start can name the kind
        self.assertIn("the default drafter cannot run: several drafters fit this model", self.refused({}))
        argv = self.start({"drafter": "dspark"})
        self.assertEqual((argv[argv.index("--spec-type") + 1], argv[argv.index("-md") + 1]), ("draft-dspark", spark))

    def test_the_place_of_a_drafter_s_experts_is_refused_where_there_are_none(self):
        self.assertIn("this start has none", self.refused({"draft_cpu_moe": True}))  # the MTP head
        fixtures.dflash2_gguf(self.folder)
        self.assertIn("the dflash2 drafter of this start has none", self.refused({"drafter": "dflash2", "draft_cpu_moe": False}))
        fixtures.dspark_gguf(self.folder)
        for on_host in (True, False):
            self.assertEqual("-cmoed" in self.start({"drafter": "dspark", "draft_cpu_moe": on_host}), on_host)
        self.assertNotIn("-cmoed", self.start({"drafter": "dspark"}))  # the whole model is on the card, and so are they

    def test_drafts_that_a_model_with_nothing_to_draft_with_is_asked_for_are_refused(self):
        # `spec` above 0 is the draft length: for a GGUF with no MTP head and no drafter that fits there is nothing to draft with, and the flags of the MTP head's
        # drafts of a file that has none (`--spec-type draft-mtp`) would make llama-server fail to load it or run with none
        headless = self.app.register(fixtures.qwen4_gguf(self.folder, stem="headless", **{"qwen4exp.nextn_predict_layers": None}), {})
        self.id = headless["id"]
        message = self.refused({"spec": 3})
        self.assertIn("spec 3", message)
        self.assertIn("MTP head", message)
        self.assertNotIn("--spec-type", self.start({}))  # no drafts asked for, none made
        self.assertNotIn("--spec-type", self.start({"spec": 0}))
        fixtures.dflash2_gguf(self.folder, "any-name.gguf")  # a drafter that fits: the same option is its draft length
        self.assertEqual(self.start({"spec": 2})[-1], "2")

    def test_a_start_with_no_drafts_gets_a_row_with_no_drafter(self):
        # `plan_request` did not pass `spec` on, so the row of a start with `spec` 0 counted the head or the drafter that the engine does not load
        descriptor = self.app.registry.get(self.id)["descriptor"]
        rows = [self.app.decide(descriptor, self.hardware, None, None, request)["engines"]["llama-vulkan"] for request in (None, {"spec": 0})]
        self.assertEqual([row["config"]["drafter"] for row in rows], ["mtp", None])
        self.assertEqual(rows[0]["engine_vram"]["fixed_bytes"] - rows[1]["engine_vram"]["fixed_bytes"], descriptor["bytes"]["mtp"])  # no list for this tokenizer: the MTP block alone
        plan = self.app.start_plan(self.app.registry.get(self.id), "llama-vulkan", {"spec": 0}, self.hardware)["config"]
        self.assertEqual((plan["spec"], "drafter" in plan), (0, False))
        # a model with no head, whose default is the drafter that fits it: it is not looked for, and two that fit do not refuse a start that wants none
        headless = self.app.register(fixtures.qwen4_gguf(self.folder, stem="headless", **{"qwen4exp.nextn_predict_layers": None}), {})
        self.id = headless["id"]
        fixtures.dflash2_gguf(self.folder, "a.gguf")
        entry = self.app.registry.get(self.id)
        self.assertEqual(self.app.start_plan(entry, "llama-vulkan", {}, self.hardware)["config"]["drafter"], "dflash2")
        self.assertNotIn("drafter", self.app.start_plan(entry, "llama-vulkan", {"spec": 0}, self.hardware)["config"])
        fixtures.dflash2_gguf(self.folder, "b.gguf")
        self.assertIn("several DFlash2 drafters fit this model", self.refused({}))
        self.assertNotIn("--spec-type", self.start({"spec": 0}))
        looked = []
        self.adapter.draft_model = lambda descriptor, kind=None: looked.append(descriptor["id"]) or (None, "none")
        self.app.decide(entry["descriptor"], self.hardware, None, None, {"spec": 0})
        self.assertEqual(looked, [])

    def test_the_draft_vocabulary_is_refused_for_a_start_that_does_not_draft_with_the_head(self):
        # `draft_vocab` is the MTP head's list of tokens: with the DFlash2 drafter as the row's default (or no drafts) the option was accepted and dropped, as if it did something
        self.assertIn("draft-mtp", self.start({"draft_vocab": "/lists/v.txt", "spec": 1}))  # a model with a head: its list
        self.assertIn("this start drafts with nothing (spec 0 asks for no drafts)", self.refused({"draft_vocab": "/lists/v.txt", "spec": 0}))
        headless = self.app.register(fixtures.qwen4_gguf(self.folder, stem="headless", **{"qwen4exp.nextn_predict_layers": None}), {})
        self.id = headless["id"]
        self.assertIn("MTP head", self.refused({"draft_vocab": "/lists/v.txt"}))  # nothing to draft with
        fixtures.dflash2_gguf(self.folder, "any-name.gguf")
        self.assertIn("draft_vocab is the MTP head's list of tokens: this start drafts with the dflash2 drafter", self.refused({"draft_vocab": "/lists/v.txt"}))
        status = self.app.start_engine(self.id, "llama-vulkan", {})
        self.assertNotIn("LLAMA_MTP_DRAFT_VOCAB_FILE", status["env"] or {})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        self.supervisor.stop(wait=True)

    def test_the_decision_made_for_a_listing_is_the_start_s_too(self):
        # a model with an adopted start is decided for the listing and for the start it tells clients about: with a context adopted that is two decisions (the second
        # is made for the context), not three, each of which looks for the drafter of a model that has no head
        headless = self.app.register(fixtures.qwen4_gguf(self.folder, stem="headless", **{"qwen4exp.nextn_predict_layers": None}), {})
        self.app.registry.set_start(headless["id"], {"engine": "llama-vulkan", "options": {"max_context": 8192}})
        entry = self.app.registry.get(headless["id"])
        with mock.patch.object(self.app, "decide", wraps=self.app.decide) as decide:
            view = self.app.model_view(entry, self.hardware)
        self.assertEqual(view["start"]["max_context"], 8192)
        self.assertEqual(len(decide.call_args_list), 2)

    def test_a_gguf_with_no_mtp_head_drafts_with_the_drafter_that_fits_it_by_default(self):
        headless = self.app.register(fixtures.qwen4_gguf(self.folder, stem="headless", **{"qwen4exp.nextn_predict_layers": None}), {})
        self.id = headless["id"]
        self.assertNotIn("--spec-type", self.start({}))  # none fits it yet: no drafts
        drafter = fixtures.dflash2_gguf(self.folder, "any-name.gguf")
        argv = self.start({})
        self.assertEqual(argv[argv.index("--spec-type"):],
                         ["--spec-type", "draft-dflash2", "-md", drafter, "-ngld", "all", "--spec-draft-n-max", "3"])
        row = self.app.decide(self.app.registry.get(self.id)["descriptor"], self.hardware)["engines"]["llama-vulkan"]
        self.assertEqual((row["config"]["drafter"], row["config"]["spec"], row["config"]["draft_vocab"]), ("dflash2", 3, None))
        self.assertEqual(self.start({"spec": 2})[-1], "2")  # the options still override
        self.assertNotIn("--spec-type", self.start({"spec": 0}))  # and a start that asks for no drafts has none
        self.assertIn("MTP head", self.refused({"drafter": "mtp"}))

    def test_the_drafter_option_of_another_engine_is_its_own(self):
        # strata-inkling's `drafter` (dflash2 or off) is not llama.cpp's: it makes no row again and asks for no drafter file. The decision of the start does look
        # (the build lists inkling2_loop, as the real ones do, and a GGUF with no head gets its default drafter): once, with no other lookup for the option
        with open(os.path.join(self.dir, "build", "vulkan", "architectures.txt"), "a") as stream:
            stream.write("inkling2_loop\n")
        looked = []
        self.adapter.draft_model = lambda descriptor, kind=None: looked.append(1) or (None, "none")
        directory = os.path.join(self.dir, "inkling")
        os.makedirs(directory)
        app = httpd.App(self.cfg, registry.Registry(os.path.join(self.dir, "data2")), benchdb.BenchDB(os.path.join(self.dir, "data2")),
                        self.supervisor, {"llama-vulkan": self.adapter, "strata-inkling": helpers.inkling_adapter(self.dir)},
                        lambda: self.hardware)
        model = helpers.inkling_model(directory)
        app.registry.add(model["descriptor"], {})
        with mock.patch.object(app, "decide", wraps=app.decide) as decide:
            app.start_engine(model["id"], "strata-inkling", {"drafter": "off"})
        self.supervisor.stop(wait=True)
        self.assertEqual(len(decide.call_args_list), 1)  # the first decision only: no row made again for the option
        self.assertEqual(looked, [1])  # its lookup, none more for the option


class SlidingWindowRequestTest(Case):
    """A start of a GGUF with sliding-window layers (`matrix._llama_swa_layout`) through the launcher: its terms are measured, so a context that the card cannot hold is refused
    (`bad_options`), as a MoE model's is, and not taken as asked."""

    def setUp(self):
        super().setUp()
        self.models = os.path.join(self.dir, "models")
        os.makedirs(self.models)
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"), "port": 0},
                               env={}, file_path=os.path.join(self.dir, "none.json"))
        self.supervisor = supervisor.Supervisor(self.cfg["state_dir"], helpers.patient(20), 2, 0.05)
        build = os.path.join(self.dir, "build", "vulkan")
        os.makedirs(os.path.join(build, "bin"))
        with open(os.path.join(build, "architectures.txt"), "w") as stream:
            stream.write("muse-glimmer\n")
        wrapper = fixtures.engine_wrapper(os.path.join(build, "bin"), "llama-server", "llama", "--fake-chunk-delay-s", "0.002")
        self.adapter = LlamaAdapter("llama-vulkan", wrapper, kv_type="q4_0", models_dir=self.models, port_base=ports.port_base("llama-vulkan"))
        self.hardware = fixtures.fake_hardware(vram_mib=3072)  # the file's few megabytes fit; 1,048,576 tokens of 4,768 bytes (4.5 GiB) do not
        self.app = httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]),
                             self.supervisor, {"llama-vulkan": self.adapter}, lambda: self.hardware)
        self.id = self.app.register(fixtures.swa_gguf(self.models), {})["id"]

    def tearDown(self):
        self.supervisor.shutdown()
        super().tearDown()

    def test_a_context_the_card_cannot_hold_is_refused_and_one_that_it_holds_starts(self):
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(self.id, "llama-vulkan", {"max_context": 1 << 20})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "bad_options"))
        self.assertRegex(raised.exception.message, r"max_context 1048576 does not fit: the context does not fit the card at -ub 512: \d+ tokens at most")
        self.assertEqual(self.supervisor.status()["state"], "stopped")  # nothing was started
        row = self.app.decide(self.app.registry.get(self.id)["descriptor"], self.hardware, 1 << 20)["engines"]["llama-vulkan"]
        self.assertLess(row["config"]["max_context"], 1 << 20)
        fits = row["config"]["max_context"]
        argv = self.app.start_engine(self.id, "llama-vulkan", {"max_context": fits})["argv"]
        self.assertEqual(argv[argv.index("-c") + 1], str(fits))
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())


class ExpertCacheRequestTest(Case):
    """The start options of the expert cache through the launcher: the row is made again for the draft micro-batch, the cache and the load mode
    that a start asks for, the build without the cache refuses its two options, and the engine gets the flags."""

    CONTEXT = 65536  # the draft's micro-batch of 128 saves 96 MiB of scores at this context: less than the room of the card that finds

    def setUp(self):
        super().setUp()
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"), "port": 0},
                               env={}, file_path=os.path.join(self.dir, "none.json"))
        self.cfg["cost"] = {"llama_cache_margin_mib": 64}  # the synthetic file's trunk experts are 474 MiB: see test_matrix.LlamaNemochonkTest.MARGIN
        self.supervisor = supervisor.Supervisor(self.cfg["state_dir"], helpers.patient(20), 2, 0.05)
        self.hardware = fixtures.fake_hardware(vram_mib=24560)
        adapters = {name: LlamaAdapter(name, fixtures.engine_wrapper(self.dir, name, "llama"), kv_type="q4_0", patched=patched, moe_cache=cache,
                                       defer_to=() if patched else ("llama-vulkan", "llama-hip"), port_base=ports.port_base(name))
                    for name, patched, cache in (("llama-hip", True, False), ("llama-next-hip", False, True))}
        for adapter in adapters.values():  # the fixtures' fake builds list no architectures: the synthetic file is read by the second pair
            adapter.architectures = lambda adapter=adapter: frozenset({"nemochonk"} if adapter.name == "llama-next-hip" else {"llama"})
        self.app = httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]),
                             self.supervisor, adapters, lambda: self.hardware)
        self.id = self.app.register(fixtures.nemochonk_gguf(self.dir), {})["id"]
        self.entry = self.app.registry.get(self.id)
        self.hardware = self.card()

    def tearDown(self):
        self.supervisor.shutdown()
        super().tearDown()

    def card(self):
        """The smallest card on which the plan holds a cache of at least 128 MiB (the synthetic file's experts are small)."""
        for vram in range(1000, 24560, 16):
            hardware = fixtures.fake_hardware(vram_mib=vram)
            row = self.app.decide(self.entry["descriptor"], hardware, self.CONTEXT)["engines"]["llama-next-hip"]
            if row["config"].get("moe_cache_mib", 0) >= 128:
                return hardware
        self.fail("no card has a cache for the synthetic file")

    def plan(self, options, engine="llama-next-hip"):
        return self.app.start_plan(self.entry, engine, {"max_context": self.CONTEXT, **options}, self.hardware)

    def test_the_row_for_a_start_is_made_for_what_it_asks(self):
        base = self.plan({})["config"]
        self.assertEqual((base["cpu_moe_layers"], base["load_mode"], base["moe_cache_cpu_share"], base["threads"]), (38, "none", 0.9, 14))
        self.assertEqual(base["draft_ubatch"], 32)  # planned at 32 rows (`llama_draft_ubatch`): nothing measurable in speed, 1962 MiB less of the card at 1M tokens
        # llama-server's own micro-batch for the draft context (the target's 512) takes context from the cache, and the engine is told what was asked
        bigger = self.plan({"draft_ubatch": 512})["config"]
        self.assertEqual(bigger["draft_ubatch"], 512)
        self.assertLess(bigger.get("moe_cache_mib", 0), base["moe_cache_mib"])  # the smallest card that held a cache of 128 MiB has none left for it
        # a cache that was asked for is the cache, a load mode that was asked for is the mode
        asked = self.plan({"moe_cache_mib": 192, "load_mode": "mmap"})["config"]
        self.assertEqual((asked["moe_cache_mib"], asked["load_mode"]), (192, "mmap"))
        self.assertNotIn("moe_cache_cpu_share", asked)  # the share was measured with the pinned mode: the row made for the mapped mode has none
        # and the request's own keys win over the row's, as for every option
        self.assertEqual(self.plan({"moe_cache_cpu_share": 0.5, "threads": 8})["config"]["threads"], 8)
        # a cache of 0 is no cache: the whole layers plan
        none = self.plan({"moe_cache_mib": 0})["config"]
        self.assertEqual(none["moe_cache_mib"], 0)
        self.assertNotIn("load_mode", none)

    def test_the_row_for_a_start_is_made_for_its_ubatch(self):
        # on HIP each row of the micro-batch costs 6 bytes for every cached token (`llama_nemochonk_hip_target_row_bytes`): 512 rows more at 65,536 tokens are 192 MiB
        # that the cache gives up. The request reached the matrix's plan (`llama_ubatch`) but `App.decide` did not pass it on, so the row stayed the one for 512
        for vram in range(1000, 24560, 16):  # the smallest card whose cache can give up 192 MiB and keep 128
            self.hardware = fixtures.fake_hardware(vram_mib=vram)
            row = self.app.decide(self.entry["descriptor"], self.hardware, self.CONTEXT)["engines"]["llama-next-hip"]
            if row["config"].get("moe_cache_mib", 0) >= 320:
                break
        base = self.plan({})["config"]
        self.assertEqual(self.plan({"ubatch": 512})["config"]["moe_cache_mib"], base["moe_cache_mib"])  # llama-server's own
        bigger = self.plan({"ubatch": 1024})["config"]
        self.assertEqual((bigger["ubatch"], base["moe_cache_mib"] - bigger["moe_cache_mib"]), (1024, 192))

    def test_the_layers_on_the_host_that_a_start_asks_for_are_judged_by_the_plan(self):
        # `--n-cpu-moe` is the fewest first layers that make the weights and the context fit, and the cache serves every block of the trunk: a start that keeps fewer of
        # them on the host is refused with the plan's count (it used to start, and fail at the load or at the first long prompt), one that keeps the plan's is the plan
        base = self.plan({})["config"]
        self.assertEqual(base["cpu_moe_layers"], 38)
        with self.assertRaises(httpd.ApiError) as raised:
            self.plan({"cpu_moe_layers": 37})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "engine_not_runnable"))
        self.assertIn("--n-cpu-moe 37", raised.exception.message)
        self.assertIn("at least 38", raised.exception.message)
        self.assertEqual(self.plan({"cpu_moe_layers": 38})["config"], base)
        # a start with no cache is the whole layers plan, and its count is the one that is asked of it
        whole = self.plan({"moe_cache_mib": 0})["config"]["cpu_moe_layers"]
        self.assertGreater(whole, 0)
        with self.assertRaises(httpd.ApiError) as raised:
            self.plan({"moe_cache_mib": 0, "cpu_moe_layers": whole - 1})
        self.assertIn("at least %d" % whole, raised.exception.message)
        self.assertEqual(self.plan({"moe_cache_mib": 0, "cpu_moe_layers": whole + 1})["config"]["cpu_moe_layers"], whole + 1)

    def test_the_row_for_a_start_is_made_for_its_prompt_cache(self):
        # llama-server's prompt cache is host RAM that the pinned load mode counts: one that is asked for is the one the row counts (`llama_prompt_cache_mib`), so a
        # start that asks for the whole 8 GiB on a machine that cannot hold it beside the pinned experts falls back to the mapped mode, and one that asks for none stays pinned
        memory = matrix._llama_memory(self.entry["descriptor"], matrix.Context(self.hardware, {}, matrix.constants()), "llama-next-hip")
        held = 28 * self.entry["descriptor"]["bytes"]["experts_by_layer"][3] + memory["embd_on_host"] + memory["checkpoints"] + int(1.1 * GIB)
        floor = matrix.constants()["llama_cache_ram_left_gib"] * GIB
        self.hardware = {**self.hardware, "ram_available_mib": int(held + floor + GIB) // (1 << 20) + 2048}
        self.assertEqual(self.plan({})["config"]["load_mode"], "none")  # the plan sizes the cache to what the RAM leaves
        self.assertEqual(self.plan({"prompt_cache_mib": 0})["config"]["load_mode"], "none")
        self.assertEqual(self.plan({"prompt_cache_mib": 8192})["config"]["load_mode"], "mmap")

    def test_the_pinned_mode_that_the_ram_does_not_hold_is_refused(self):
        memory = matrix._llama_memory(self.entry["descriptor"], matrix.Context(self.hardware, {}, matrix.constants()), "llama-next-hip")
        held = 28 * self.entry["descriptor"]["bytes"]["experts_by_layer"][3] + memory["embd_on_host"] + memory["checkpoints"] + int(1.1 * GIB)
        self.hardware = {**self.hardware, "ram_available_mib": (held + 4 * GIB) // (1 << 20)}
        self.assertEqual(self.plan({})["config"]["load_mode"], "mmap")  # the fallback, with the RAM that is there
        with self.assertRaises(httpd.ApiError) as raised:
            self.plan({"load_mode": "none"})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "engine_not_runnable"))
        self.assertIn("load mode none", raised.exception.message)

    def test_the_pinned_mode_is_judged_without_a_cache_too(self):
        # with a cache of 0 the experts of whole layers stay on the host, and `-lm none` reads them into RAM that the kernel cannot take back: the start was judged as the mapped file, which
        # runs with any RAM
        self.hardware = {**self.hardware, "ram_available_mib": 4096}
        self.assertEqual(self.plan({"moe_cache_mib": 0})["config"]["no_repack"], True)  # the mapped file, whose experts are read from the disk
        with self.assertRaises(httpd.ApiError) as raised:
            self.plan({"moe_cache_mib": 0, "load_mode": "none"})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "engine_not_runnable"))
        self.assertIn("load mode none (pinned, not evictable) holds", raised.exception.message)
        self.hardware = {**self.hardware, "ram_available_mib": 32768}
        config = self.plan({"moe_cache_mib": 0, "load_mode": "none"})["config"]
        self.assertEqual((config["load_mode"], config["prompt_cache_mib"], "no_repack" in config), ("none", 512, False))

    def test_the_build_without_the_cache_refuses_its_options_and_the_start_says_so(self):
        for options in ({"moe_cache_mib": 256}, {"moe_cache_cpu_share": 0.5}):
            with self.assertRaises(httpd.ApiError) as raised:
                self.app.start_plan(self.entry, "llama-hip", options, self.hardware)
            self.assertEqual((raised.exception.status, raised.exception.code), (400, "bad_options"))
            self.assertIn("expert cache", raised.exception.message)

    def test_the_engine_gets_the_flags(self):
        status = self.app.start_engine(self.id, "llama-next-hip", {"max_context": self.CONTEXT, "draft_ubatch": 128, "moe_cache_mib": 192})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        argv = status["argv"]
        self.supervisor.stop(wait=True)
        for flag, value in (("--n-cpu-moe", "38"), ("--moe-cache-mib", "192"), ("--moe-cache-cpu-share", "0.9"), ("-lm", "none"), ("-t", "14"),
                            ("--spec-draft-n-ubatch", "128"), ("--spec-draft-n-max", "1")):
            self.assertEqual(argv[argv.index(flag) + 1], value, flag)


class AdoptedStartTest(Case):
    """The start options adopted for a model (`Registry.set_start`): a start without options, or one that names the adopted engine, begins
    with them and the request's own win key by key; a start that names another engine ignores them."""

    ADOPTED = {"engine": "llama-vulkan", "options": {"drafter": "dflash2", "spec": 3}}

    def setUp(self):
        super().setUp()
        self.models = os.path.join(self.dir, "models")
        self.folder = os.path.join(self.models, "Qwen4-35B-A3B-GGUF")
        os.makedirs(self.folder)
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"), "port": 0},
                               env={}, file_path=os.path.join(self.dir, "none.json"))
        self.supervisor = supervisor.Supervisor(self.cfg["state_dir"], helpers.patient(20), 2, 0.05)
        adapters = {name: helpers.llama_adapter(self.dir, "--fake-chunk-delay-s", "0.002", flavour=name, models_dir=self.models)
                    for name in ("llama-vulkan", "llama-hip")}
        self.hardware = fixtures.fake_hardware(vram_mib=49152)
        self.app = httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]),
                             self.supervisor, adapters, lambda: self.hardware)
        self.id = self.app.register(fixtures.qwen4_gguf(self.folder), {})["id"]
        self.drafter = fixtures.dflash2_gguf(self.folder)

    def tearDown(self):
        self.supervisor.shutdown()
        super().tearDown()

    def adopt(self, start=ADOPTED):
        self.app.registry.set_start(self.id, start)

    def start(self, engine, options):
        status = self.app.start_engine(self.id, engine, options)
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        self.supervisor.stop(wait=True)
        return status

    def draft(self, argv):
        """(the drafter's type, the most tokens it drafts) of a llama-server command."""
        return argv[argv.index("--spec-type") + 1], argv[argv.index("--spec-draft-n-max") + 1]

    def test_a_start_without_options_uses_the_adopted_ones(self):
        self.assertEqual(self.start(None, {})["engine"], "llama-vulkan")
        self.assertEqual(self.draft(self.start(None, {})["argv"]), ("draft-mtp", "1"))  # nothing is adopted yet: the default
        self.adopt()
        for engine in (None, "llama-vulkan"):
            status = self.start(engine, {})
            self.assertEqual(status["engine"], "llama-vulkan")
            self.assertEqual(self.draft(status["argv"]), ("draft-dflash2", "3"))
            self.assertEqual(status["argv"][status["argv"].index("-md") + 1], self.drafter)  # the row was made for the adopted drafter
        self.assertEqual(self.draft(self.start(None, None)["argv"]), ("draft-dflash2", "3"))

    def test_the_adopted_engine_is_started_instead_of_the_matrix_s_choice(self):
        decision = self.app.decide(self.app.registry.get(self.id)["descriptor"], self.hardware)
        self.assertEqual(decision["choice"], "llama-vulkan")  # the matrix's own, with nothing measured
        self.adopt({"engine": "llama-hip", "options": {"spec": 2}})
        status = self.start(None, {})
        self.assertEqual((status["engine"], self.draft(status["argv"])), ("llama-hip", ("draft-mtp", "2")))
        self.assertEqual(self.start("llama-vulkan", {})["engine"], "llama-vulkan")  # another engine: the matrix's row, as without it

    def test_the_requests_options_win_key_by_key(self):
        self.adopt()
        status = self.start(None, {"spec": 2})
        self.assertEqual(self.draft(status["argv"]), ("draft-dflash2", "2"))  # the drafter is adopted's, the length the request's
        self.assertEqual(self.draft(self.start("llama-vulkan", {"drafter": "mtp"})["argv"]), ("draft-mtp", "3"))
        # a context asked for makes the row again, with the adopted drafter
        argv = self.start(None, {"max_context": 16384})["argv"]
        self.assertEqual((argv[argv.index("-c") + 1], self.draft(argv)), ("16384", ("draft-dflash2", "3")))
        self.assertEqual(self.app.registry.get(self.id)["options"]["start"], self.ADOPTED)  # what was adopted is not changed by a request

    def test_the_merged_options_are_checked_like_a_request_s(self):
        self.adopt({"engine": "llama-vulkan", "options": {"drafter": "dflash2", "draft_vocab": "/lists/v.txt"}})
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(self.id, None, {})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "bad_options"))
        self.assertIn("draft_vocab", raised.exception.message)
        self.assertEqual(self.draft(self.start(None, {"drafter": "mtp"})["argv"]), ("draft-mtp", "1"))  # the request's key replaces the adopted one

    def context(self):
        """The window opencode is told for the model; Claude Code gets the same number (`claudeterm.models`)."""
        return opencode.provider_entry(self.cfg, self.app.models())["models"][self.id]["limit"]["context"]

    def started_context(self, engine=None):
        argv = self.start(engine, {})["argv"]
        return int(argv[argv.index("-c") + 1])

    def test_clients_are_told_the_context_a_start_gets(self):
        default = self.context()
        self.assertEqual(default, self.started_context())
        self.assertGreater(default, 16384)
        self.assertIsNone(self.app.models()[0]["start"])
        self.adopt({"engine": "llama-vulkan", "options": {"max_context": 16384}})
        self.assertEqual(self.started_context(), 16384)
        self.assertEqual(self.context(), 16384)  # not the default: the conversation is compacted before the server would refuse it
        self.assertEqual(self.app.models()[0]["start"], {"engine": "llama-vulkan", "max_context": 16384})
        self.assertEqual(self.app.models()[0]["decision"]["engines"]["llama-vulkan"]["config"]["max_context"], default)  # the matrix's own
        self.adopt(None)
        self.assertEqual(self.context(), default)
        self.assertIsNone(self.app.models()[0]["start"])

    def test_clients_are_told_the_row_of_the_adopted_engine(self):
        self.adopt({"engine": "llama-hip", "options": {}})  # the matrix's own choice is llama-vulkan
        self.assertEqual(self.app.models()[0]["decision"]["choice"], "llama-vulkan")
        self.assertEqual(self.app.models()[0]["start"]["engine"], "llama-hip")
        self.assertEqual(self.context(), self.started_context())
        self.adopt({"engine": "llama-hip", "options": {"max_context": 32768}})
        self.assertEqual((self.context(), self.started_context()), (32768, 32768))

    def test_a_start_that_would_be_refused_is_in_the_view_and_the_matrix_s_context_stays(self):
        default = self.context()
        self.adopt({"engine": "llama-vulkan", "options": {"drafter": "dflash2", "draft_vocab": "/lists/v.txt"}})
        start = self.app.models()[0]["start"]
        self.assertEqual((start["engine"], start["max_context"]), ("llama-vulkan", None))
        self.assertIn("draft_vocab", start["error"])
        self.assertEqual(self.context(), default)

    def test_clients_are_not_told_a_context_past_the_trained_length(self):
        # llama-server serves half of the tokens that this start asks for: opencode was told all of them, and compacted its conversation after the server had refused it
        self.hardware = fixtures.fake_hardware(vram_mib=131072)  # a card that holds them
        default = self.context()
        self.adopt({"engine": "llama-vulkan", "options": {"max_context": 2 << 20}})
        start = self.app.models()[0]["start"]
        self.assertEqual((start["engine"], start["max_context"]), ("llama-vulkan", None))
        self.assertIn("1048576 is the most llama-vulkan serves here: the model's trained length", start["error"])
        self.assertEqual(self.context(), default)

    def test_another_engine_ignores_the_adopted_options(self):
        self.adopt()
        status = self.start("llama-hip", {})
        self.assertEqual(status["engine"], "llama-hip")
        self.assertEqual(self.draft(status["argv"]), ("draft-mtp", "1"))
        self.assertNotIn("-md", status["argv"])
        status = self.start("llama-hip", {"spec": 2})
        self.assertEqual(self.draft(status["argv"]), ("draft-mtp", "2"))  # the request's options only
        self.adopt(None)
        self.assertEqual(self.draft(self.start(None, {})["argv"]), ("draft-mtp", "1"))  # nothing adopted: the default again


class CalibrationFailureTest(AppCase):
    engines = (("llama-vulkan", None), ("llama-hip", "0.002"))

    def test_engine_that_does_not_start_is_not_tried_again(self):
        self.app.calibrate(self.model, False, False)
        job = self.finished()
        self.assertEqual([step["state"] for step in job["engines"]], ["failed", "measured"], job)
        self.assertEqual(job["choice"], "llama-hip")
        self.assertEqual(self.supervisor.status()["state"], "stopped")  # start was not asked for
        decision = self.app.models()[0]["decision"]
        self.assertFalse(decision["engines"]["llama-vulkan"]["eligible"])
        self.assertFalse(decision["calibration"]["needed"])
        self.app.calibrate(self.model, False, True, ["llama-vulkan"])  # forced for one engine: only it is retried
        self.assertEqual([step["engine"] for step in self.finished()["engines"]], ["llama-vulkan"])
        self.app.calibrate(self.model, False, True)  # forced: every engine is measured again
        self.assertEqual([step["engine"] for step in self.finished()["engines"]], ["llama-vulkan", "llama-hip"])


class CalibrationInterruptedTest(AppCase):
    """What ends a calibration without saying anything of the engine it was measuring must not be recorded against that engine: the `calibration` gate then keeps
    it out of the choice, and its adopted start is refused, until somebody forces a calibration."""

    engines = (("llama-vulkan", "0.02"), ("llama-hip", "0.002"))

    def calibrating(self, state, *fake_args):
        """A calibration whose first engine runs with `fake_args` and whose step has reached `state`."""
        self.app.adapters["llama-vulkan"] = helpers.llama_adapter(self.dir, *fake_args)
        self.app.calibrate(self.model, False, False)
        self.assertTrue(helpers.wait_until(lambda: self.app.calibrator.job()["engines"][0]["state"] == state and self.supervisor.status()["pid"], 20),
                        self.app.calibrator.job())

    def failures(self):
        return self.app.calibrator.failures(self.model, self.app.hardware_key(fixtures.fake_hardware()))

    def interrupted(self):
        """The calibration has ended without a word against the engine: the job says why, and the engines after it were not tried."""
        job = self.finished()
        self.assertEqual((job["state"], [step["state"] for step in job["engines"]]), ("failed", ["failed", "pending"]), job)
        self.assertIn("stopped", job["error"])
        self.assertEqual((self.failures(), self.app.benchdb.records()), ({}, []))
        self.assertTrue(self.app.models()[0]["decision"]["engines"]["llama-vulkan"]["runnable"])

    def test_an_engine_that_was_told_to_stop_while_it_loaded(self):
        """The PC is turned off, or the service restarted: systemd ends the engine's scope first (its `After=` the service), with the launcher still up."""
        self.calibrating("loading", "--fake-load-s", "30")
        os.kill(self.supervisor.status()["pid"], signal.SIGTERM)
        self.interrupted()

    def test_an_engine_that_was_told_to_stop_while_it_was_measured(self):
        self.calibrating("measuring", "--fake-chunks", "200", "--fake-chunk-delay-s", "0.05")  # an answer of ten seconds
        os.kill(self.supervisor.status()["pid"], signal.SIGTERM)
        self.interrupted()

    def test_an_engine_that_the_launcher_stopped(self):
        self.calibrating("loading", "--fake-load-s", "30")
        self.supervisor.stop(wait=True)  # whoever asked: a stop is not the engine's failure
        self.interrupted()

    def test_an_engine_that_an_update_of_the_system_broke(self):
        """The update reached it before its turn, or while it started. The engines after it are measured, and it is once it is repaired."""
        self.app.adapters["llama-vulkan"] = helpers.llama_adapter(self.dir, "--fake-load-s", "30", "--fake-die-after-s", "0.2")
        problems, start = {}, self.app.start_engine
        lost = {"part": "libraries", "names": ["libvulkan.so.1"], "changed": []}

        def start_engine(*asked):
            if before:
                problems["llama-vulkan"] = lost
            try:
                return start(*asked)
            finally:
                problems["llama-vulkan"] = lost

        for before in (True, False):
            with self.subTest(before=before), mock.patch.object(self.app.health, "problems", side_effect=lambda: dict(problems)):
                with mock.patch.object(self.app, "start_engine", start_engine):
                    self.app.calibrate(self.model, False, True)
                    job = self.finished()
                problems.clear()  # repaired
                self.assertEqual((job["state"], [step["state"] for step in job["engines"]], job["choice"]), ("done", ["failed", "measured"], "llama-hip"), job)
                self.assertEqual("libvulkan.so.1" in job["engines"][0]["error"], before, job)
                self.assertEqual(self.failures(), {})
                decision = self.app.models()[0]["decision"]
                self.assertEqual((decision["engines"]["llama-vulkan"]["runnable"], decision["calibration"]["pending"]), (True, ["llama-vulkan"]))

    def test_an_engine_that_dies_while_it_is_measured_is_still_a_failure(self):
        """It answered the first runs, which was enough to call it measured and to choose it."""
        self.app.adapters["llama-vulkan"] = helpers.llama_adapter(self.dir, "--fake-die-at-chunk", "18")  # a warm-up and three runs of five chunks: in the last
        self.app.calibrate(self.model, False, False)
        job = self.finished()
        self.assertEqual((job["state"], [step["state"] for step in job["engines"]], job["choice"]), ("done", ["failed", "measured"], "llama-hip"), job)
        self.assertIn("exited with code 3 while serving", self.failures()["llama-vulkan"])
        self.assertEqual([record["engine"] for record in self.app.benchdb.records()], ["llama-hip"])
        self.assertFalse(self.app.models()[0]["decision"]["engines"]["llama-vulkan"]["eligible"])

    def test_an_engine_whose_requests_fail_is_still_a_failure(self):
        self.app.bench = bench.BenchRunner(self.app.benchdb, mock.Mock(side_effect=OSError("connection refused")))
        self.supervisor.stop_grace_s = 0.5  # how long the calibration waits to see whether the engine has ended: this one runs on
        self.app.calibrate(self.model, False, False)
        job = self.finished()
        self.assertEqual((job["state"], [step["state"] for step in job["engines"]], job["choice"]), ("done", ["failed", "failed"], None), job)
        self.assertIn("connection refused", self.failures()["llama-vulkan"])


class StoppingEngineTest(AppCase):
    engines = (("llama-vulkan", "0.002"),)

    def test_what_needs_the_card_waits_for_an_engine_that_is_still_stopping(self):
        """`firemine stop` answers while the engine ends. A reservation of the GPU made then was refused at once, 502 `stop_failed` ("did not stop in time"), and a
        request for a model was, 409 `engine_busy`."""
        self.supervisor.stop_grace_s = 1.0
        self.app.adapters["llama-vulkan"] = helpers.llama_adapter(self.dir, "--fake-ignore-term")
        for wants in (lambda: self.app.release_gpu(self.app.reserve_gpu("a test", "the engine is stopping", 60)["id"]), lambda: self.app.switch_model(self.model)):
            self.app.start_engine(self.model, None, {})
            self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
            self.assertEqual(self.supervisor.stop()["state"], "stopping")
            wants()
        self.assertEqual(self.supervisor.status()["state"], "ready")  # the request loaded its model


class ModelSwitchTest(AppCase):
    def post(self, port, model):
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode()
        request = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, body,
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status

    def test_a_request_naming_a_registered_model_loads_it(self):
        server = httpd.make_server(self.app, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port = server.server_address[1]
            self.assertEqual(self.supervisor.status()["state"], "stopped")
            self.assertEqual(self.post(port, self.model), 200)
            self.assertEqual(self.supervisor.status()["model_id"], self.model)
            self.supervisor.stop(wait=True)
            with self.assertRaises(urllib.error.HTTPError) as raised:  # an unknown name selects nothing
                self.post(port, "someone-elses-model")
            self.assertEqual(raised.exception.code, 503)
            raised.exception.close()
        finally:
            server.shutdown()
            server.server_close()


class OpencodeTest(AppCase):
    def test_provider_entry_and_install(self):
        entry = opencode.provider_entry({**self.cfg, "host": "0.0.0.0", "port": 8080, "api_key": "k"}, self.app.models())
        self.assertEqual(entry["options"], {"baseURL": "http://127.0.0.1:8080/v1", "apiKey": "{env:FIREMINE_API_KEY}"})
        self.assertEqual(entry["models"][self.model]["limit"], {"context": 32768, "output": 8192})
        path = os.path.join(self.dir, "opencode", "opencode.json")
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as stream:
            json.dump({"theme": "dark", "provider": {"other": {"name": "kept"}}}, stream)
        self.assertFalse(opencode.installed(path, entry))
        written = opencode.install(path, entry)
        self.assertEqual((written["theme"], written["provider"]["other"]), ("dark", {"name": "kept"}))
        self.assertEqual(written["provider"]["firemine"], entry)
        self.assertTrue(opencode.installed(path, entry))
        with open(path, "w") as stream:
            stream.write("// comments make this JSONC\n{}")
        with self.assertRaises(opencode.OpencodeError):
            opencode.install(path, entry)


if __name__ == "__main__":
    unittest.main()
