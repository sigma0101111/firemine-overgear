"""overgear.adaptercheck: the check of a bump's final job that the launcher's adapters still fit the engine at the new commit.

Nothing of the user's machine is read: the run configurations, the registry (a `registry.json` in a temporary data directory, with model files that exist) and the configuration are temporary ones the tests give to `main`; the "pinned checkout"
and the "variant tree" are two directories with a fake `terminal/serve/server.py` each (the two functions the check calls, with the real signatures), and the
`llama-server` is a script that prints a help text. The servers run in subprocesses of this interpreter, as the check runs them with the launcher's venv python."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import adaptercheck, trees

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# What the pinned server does with the run configuration of the launcher: the config's arguments, then the drafter's flag it adds, and the environment of the
# config with a variable of its own. The variant's server is the same text with the placeholders of `variant_server` filled in.
SERVER = '''
def engine_args(cfg, exe=None, *, announce=True):
    args = list(cfg["args"])
    args += ["--draft-conf", "0.7"]
    {args_edit}
    return args


def child_env(cfg, *, offline=False):
    env = dict(cfg.get("env") or {{}})
    env["SERVER_OFFLINE"] = "1" if offline else "0"
    {env_edit}
    return env
'''
PASSTHROUGH = "pass"
CONFIG = {"exe": "/launcher/build-strata-q4/strata", "args": ["--pack", "/m/pack", "--spec", "4", "--spec-min-p", "0.5", "--ple-io"], "cwd": "/launcher",
          "env": {"STRATA_ROUTE_WIN": "1", "GPU_PINNED_MIN_XFER_SIZE": "1048576"}}


def write(path, text, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    if mode:
        os.chmod(path, mode)


def read_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def server_tree(root, args_edit=PASSTHROUGH, env_edit=PASSTHROUGH):
    """A tree with `terminal/serve/server.py` of the fake server; the two edits are the line of code that changes `args` and `env` (`pass` for none)."""
    write(os.path.join(root, "terminal", "serve", "__init__.py"), "")
    write(os.path.join(root, "terminal", "serve", "server.py"), SERVER.format(args_edit=args_edit, env_edit=env_edit))
    return root


class StrataBase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = os.path.realpath(scratch.name)
        self.checkout = server_tree(os.path.join(self.scratch, "checkout"))
        self.tree = os.path.join(self.scratch, "tree")
        self.bin = os.path.join(self.scratch, "variant", "build")
        self.run_dir = os.path.join(self.scratch, "state", "run")
        self.data_dir = os.path.join(self.scratch, "data")
        self.registry = Registry(self.data_dir)
        self.registry_file = os.path.join(self.data_dir, "registry.json")
        self.config = firemine_config.defaults()
        self.config["strata_q4"]["python"] = self.config["strata"]["python"] = sys.executable
        for family, name in (("strata", "strata"), ("strata-q4", "strata-q4")):
            patcher = mock.patch.dict(trees.FAMILIES, {family: trees.Family(family, self.checkout, f"/x/build-{name}.sh", f"/x/{name}-patches")})
            patcher.start()
            self.addCleanup(patcher.stop)
        write(os.path.join(self.bin, "strata"), "#!/bin/sh\n", 0o755)
        self.install("model-a")
        self.run_config("strata-q4-model-a.json")

    def install(self, model_id):
        """A model of the registry whose file is there."""
        path = os.path.join(self.scratch, "models", model_id + ".gguf")
        write(path, "")
        self.registry.add({"id": model_id, "name": model_id, "path": path, "files": [path], "arch": "qwen35"}, {})
        return path

    def variant(self, **edits):
        return server_tree(self.tree, **edits)

    def run_config(self, name, config=None):
        write(os.path.join(self.run_dir, name), json.dumps(config or CONFIG))

    def check(self, family="strata-q4"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = adaptercheck.main([family, self.tree, self.bin], config=self.config, run_dir=self.run_dir, registry_file=self.registry_file)
        return code, out.getvalue()


class StrataTest(StrataBase):
    def test_adaptercheck_passes_when_the_servers_agree(self):
        self.variant()
        code, text = self.check()
        self.assertEqual(code, 0, text)
        self.assertIn("strata-q4-model-a.json", text)

    def test_what_the_variant_adds_is_no_difference(self):
        """A flag and a variable that only the variant's server has: the adapter sets neither, so nothing it sets is lost."""
        self.variant(args_edit='args += ["--new-flag", "7"]', env_edit='env["NEW_VARIABLE"] = "1"')
        code, text = self.check()
        self.assertEqual(code, 0, text)

    def test_adaptercheck_names_a_dropped_flag(self):
        self.variant(args_edit='args = [word for word in args if word not in ("--spec-min-p", "0.5")]')
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("--spec-min-p", text)
        self.assertIn("strata-q4-model-a.json", text)

    def test_a_renamed_flag_is_a_dropped_one_and_a_changed_value_is_named(self):
        self.variant(args_edit='args = ["--speculate" if word == "--spec" else word for word in args]; args[args.index("--pack") + 1] = "/elsewhere"')
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("--spec", text)
        self.assertIn("--pack", text)
        self.assertIn("/elsewhere", text)

    def test_a_flag_given_as_flag_equals_value_is_the_flag_and_a_dropped_one_is_named(self):
        self.run_config("strata-q4-model-a.json", {**CONFIG, "args": [*CONFIG["args"], "--a=1", "--b=x=y"]})
        self.variant(args_edit='args = [word for word in args if not word.startswith("--a=")]')
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("the flag --a (1) is passed by the pinned server and not by the new one", text)
        self.assertNotIn("--b", text)
        self.variant(args_edit='args = ["--a=2" if word == "--a=1" else word for word in args]')
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("the flag --a changes: the pinned server passes 1, the new one 2", text)
        self.variant(args_edit='args = [piece for word in args for piece in (word.split("=", 1) if word == "--a=1" else [word])]')  # `--a 1` for `--a=1` is the same flag
        self.assertEqual(self.check()[0], 0)

    def test_a_dropped_or_renamed_variable_is_named(self):
        self.variant(env_edit='env["STRATA_ROUTING"] = env.pop("STRATA_ROUTE_WIN"); env.pop("GPU_PINNED_MIN_XFER_SIZE"); env["SERVER_OFFLINE"] = "maybe"')
        code, text = self.check()
        self.assertEqual(code, 1, text)
        for name in ("STRATA_ROUTE_WIN", "GPU_PINNED_MIN_XFER_SIZE", "SERVER_OFFLINE"):
            self.assertIn(name, text)
        self.assertNotIn("STRATA_ROUTING", text)  # a variable that only the variant has is no loss

    def test_every_run_config_of_the_family_is_compared_and_each_failure_is_named(self):
        """`strata-q4-*.json` is the engine strata-q4's, `strata-inkling-*.json` strata-inkling's and the other `strata-*.json` files strata's: the family strata reads the last
        two, strata-q4 the first. A file of another engine or another kind is not read, whatever it holds (here: one that is not JSON)."""
        inkling = os.path.join("src", "inkling2", "strata-inkling")
        write(os.path.join(self.bin, inkling), "#!/bin/sh\n", 0o755)
        for model in ("model-b", "model-c", "model-d"):
            self.install(model)
        self.run_config("strata-q4-model-b.json")
        self.run_config("strata-inkling-model-c.json", {**CONFIG, "exe": "/launcher/build-strata/" + inkling})
        self.run_config("strata-model-d.json", {**CONFIG, "exe": "/launcher/build-strata/strata"})
        write(os.path.join(self.run_dir, "strata-q4-notes.txt"), "not json")
        write(os.path.join(self.run_dir, "comfyui-image.json"), "not json")
        self.variant(args_edit='args = [word for word in args if word != "--ple-io"]')
        names = ("strata-q4-model-a.json", "strata-q4-model-b.json", "strata-inkling-model-c.json", "strata-model-d.json")
        code, text = self.check("strata-q4")
        self.assertEqual((code, [name for name in names if name in text]), (1, list(names[:2])), text)
        code, text = self.check("strata")
        self.assertEqual((code, [name for name in names if name in text]), (1, list(names[2:])), text)

    def test_a_run_config_of_a_model_that_is_not_registered_or_whose_file_is_gone_is_skipped_and_named(self):
        """The run directory still holds the configurations of models that were deleted: the configurations of `model-b` (not in the registry) and `model-c` (registered, its file gone)
        are not read at all (neither is a JSON file), and the check says it skipped them."""
        path = self.install("model-c")
        os.unlink(path)
        write(os.path.join(self.run_dir, "strata-q4-model-b.json"), "not json: nobody reads it")
        self.run_config("strata-q4-model-c.json", {**CONFIG, "exe": "/launcher/build-strata-q4/gone"})
        self.variant()
        code, text = self.check()
        self.assertEqual(code, 0, text)
        self.assertIn("checked strata-q4-model-a.json", text)
        self.assertIn("skipped strata-q4-model-b.json: the registry lists no model model-b", text)
        self.assertRegex(text, r"skipped strata-q4-model-c.json: the model's file .*model-c.gguf is not there")
        self.assertNotIn("cannot be read as a run configuration", text)
        self.variant(args_edit='args = [word for word in args if word != "--ple-io"]')  # what is compared still fails the check
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("strata-q4-model-a.json: the flag --ple-io", text)

    def test_a_family_whose_run_configs_are_all_of_models_that_are_gone_fails_the_check_and_says_so(self):
        self.variant()
        os.unlink(os.path.join(self.scratch, "models", "model-a.gguf"))
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("skipped strata-q4-model-a.json", text)
        self.assertIn("no run configuration of strata-q4 in", text)
        self.assertIn("of a model that is registered with its files in place: nothing was compared", text)

    def test_a_registry_that_is_not_there_has_no_model_and_one_that_is_not_the_launchers_fails_the_check(self):
        self.variant()
        os.unlink(self.registry_file)
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("skipped strata-q4-model-a.json: the registry lists no model model-a", text)
        write(self.registry_file, "{\"models\": 7}")
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("the check cannot run", text)

    def test_the_registry_is_read_only_even_when_a_model_changed_since_the_launcher_classified_it(self):
        """`Registry.list()` classifies a model again when its files changed and writes `registry.json` back; the check must leave the file and its directory as they are."""
        self.variant()
        path = self.install("model-b")
        write(path, "the file changed after it was classified")  # its signature is not the registry's any more
        self.run_config("strata-q4-model-b.json")
        before = (read_bytes(self.registry_file), sorted(os.walk(self.data_dir)))
        code, text = self.check()
        self.assertEqual(code, 0, text)
        self.assertIn("checked strata-q4-model-b.json", text)
        self.assertEqual((read_bytes(self.registry_file), sorted(os.walk(self.data_dir))), before)
        copy = os.path.join(self.scratch, "copy")  # the premise: the launcher's own listing of the same registry writes it
        shutil.copytree(self.data_dir, copy)
        Registry(copy).list()
        self.assertNotEqual(read_bytes(os.path.join(copy, "registry.json")), before[0])

    def test_the_exe_of_each_side_is_its_own(self):
        """The pinned server is given the exe of the launcher's configuration, the variant's the same program from the variant's binary directory."""
        self.variant()
        for root, argument in ((self.checkout, CONFIG["exe"]), (self.tree, os.path.join(self.bin, "strata"))):
            write(os.path.join(root, "terminal", "serve", "server.py"), SERVER.format(args_edit='args += ["--exe", exe]', env_edit=PASSTHROUGH))
        code, text = self.check()
        self.assertEqual(code, 1, text)  # the two exe paths differ, so the flag's value differs: the point is which exe each server was given
        self.assertIn(CONFIG["exe"], text)
        self.assertIn(os.path.join(self.bin, "strata"), text)

    def test_a_path_of_the_tree_is_not_a_difference(self):
        """A value that holds the tree it is run from (the tools directory of the server's own tree) is the same value for the check."""
        write(os.path.join(self.checkout, "terminal", "serve", "server.py"), SERVER.format(args_edit=PASSTHROUGH, env_edit='env["TOOLS"] = %r' % (self.checkout + "/terminal/tools")))
        write(os.path.join(self.tree, "terminal", "serve", "__init__.py"), "")
        write(os.path.join(self.tree, "terminal", "serve", "server.py"), SERVER.format(args_edit=PASSTHROUGH, env_edit='env["TOOLS"] = %r' % (self.tree + "/terminal/tools")))
        code, text = self.check()
        self.assertEqual(code, 0, text)

    def test_a_server_that_cannot_be_imported_fails_the_check_and_says_which(self):
        self.variant()
        write(os.path.join(self.tree, "terminal", "serve", "server.py"), "raise RuntimeError('a refactor of upstream')\n")
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("a refactor of upstream", text)
        self.assertIn(self.tree, text)

    def test_a_tree_without_a_server_and_a_family_without_a_run_config_fail(self):
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn(os.path.join(self.tree, "terminal", "serve", "server.py"), text)
        self.variant()
        code, text = self.check("strata")  # no strata-*.json in the run directory: nothing was compared, so nothing was shown
        self.assertEqual(code, 1, text)
        self.assertIn("no run configuration", text)

    def test_nothing_is_written_to_the_run_directory_or_to_either_tree(self):
        """The launcher's own files are read only; the servers write no bytecode beside their sources."""
        self.variant()
        before = {root: sorted(os.walk(root)) for root in (self.run_dir, self.checkout, self.tree)}
        stamps = {path: os.stat(path).st_mtime_ns for path in (os.path.join(self.run_dir, "strata-q4-model-a.json"),)}
        code, text = self.check()
        self.assertEqual(code, 0, text)
        self.assertEqual({root: sorted(os.walk(root)) for root in before}, before)
        self.assertEqual({path: os.stat(path).st_mtime_ns for path in stamps}, stamps)

    def test_a_usage_error_is_exit_2_and_a_command_line_that_is_not_a_check_is_refused(self):
        for argv in ([], ["strata-q4"], ["nosuch", self.tree, self.bin]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                adaptercheck.main(argv, config=self.config, run_dir=self.run_dir, registry_file=self.registry_file)
            self.assertEqual(raised.exception.code, 2)

    def test_the_module_runs_as_a_check_of_the_command_line(self):
        """`python3 -m overgear.adaptercheck` is the argv of the check: the usage error of a wrong family is exit 2 and says the families."""
        done = subprocess.run([sys.executable, "-m", "overgear.adaptercheck", "nosuch", self.tree, self.bin], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(done.returncode, 2)
        self.assertIn("strata-q4", done.stderr)


# What `llama-server --help` prints, in the shape of upstream's: the flags of a row in its first column, with their aliases, then the argument and the text.
HELP = """----- common params -----

-h,    --help, --usage                  print usage and exit
-m,    --model FNAME                    model path
-c,    --ctx-size N                     size of the prompt context (default: 0, 0 = loaded from model)
-ub,   --ubatch-size N                  physical maximum batch size (default: 512)
-ngl,  --gpu-layers, --n-gpu-layers N   max. number of layers to store in VRAM
-fa,   --flash-attn [on|off|auto]       set Flash Attention use
-ctk,  --cache-type-k TYPE              KV cache data type for K
-ctv,  --cache-type-v TYPE              KV cache data type for V
-nr,   --no-repack                      disable weight repacking
--n-cpu-moe N                           keep the MoE weights of the first N layers in the CPU
--device <dev1,dev2,..>                 comma-separated list of devices to use for offloading
--host HOST                             ip address to listen on
--port PORT                             port to listen on
--alias STRING                          set model name alias
--offline                               do not use the network
--jinja, --no-jinja                     use jinja template for chat
-np,   --parallel N                     number of parallel sequences to decode
--spec-type TYPE                        type of speculative decoding to use
--spec-draft-n-max N                    number of tokens to draft for speculative decoding
-md,   --model-draft FNAME              draft model for speculative decoding
-ngld, --gpu-layers-draft N             max. number of draft model layers to store in VRAM
-ctkd, --cache-type-k-draft TYPE        KV cache data type for K for the draft model
-ctvd, --cache-type-v-draft TYPE        KV cache data type for V for the draft model
"""
ARCH = 'static const std::map<llm_arch, const char *> LLM_ARCH_NAMES = {{\n{rows}    {{ LLM_ARCH_UNKNOWN, "(unknown)" }},\n}};\n'


def arch_table(*names):
    return ARCH.format(rows="".join('    {{ LLM_ARCH_{0}, "{1}" }},\n'.format(name.upper(), name) for name in names))


class LlamaBase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = os.path.realpath(scratch.name)
        self.tree = os.path.join(self.scratch, "tree")
        self.bin = os.path.join(self.scratch, "variant", "build", "bin")
        self.data_dir = os.path.join(self.scratch, "data")
        self.registry = Registry(self.data_dir)
        self.config = firemine_config.defaults()
        self.config["llama"]["llama-vulkan"]["kv_type"] = "q4_0"  # `-fa on -ctk q4_0 -ctv q4_0`
        self.write_tree("qwen35", "deepseek41")
        self.write_server(HELP)
        self.register("qwen", "qwen35", {"engine": "llama-vulkan", "options": {"max_context": 4096, "ubatch": 512, "spec": 3}})
        self.register("deepseek", "deepseek41", {"engine": "llama-hip", "options": {"max_context": 8192, "no_repack": True, "cpu_moe_layers": 30, "expert_readahead": True}})

    def write_tree(self, *architectures):
        write(os.path.join(self.tree, "src", "llama-arch.cpp"), arch_table(*architectures))

    def write_server(self, help_text, exit_code=0):
        write(os.path.join(self.bin, "llama-server"), "#!/bin/sh\ncat <<'EOF'\n%sEOF\nexit %d\n" % (help_text, exit_code), 0o755)

    def register(self, model_id, arch, start=None):
        """A registered model whose file is there (the check looks for it, as the registry's listing does not name a model that was deleted)."""
        options = {"start": start} if start else {}
        path = os.path.join(self.scratch, "models", model_id + ".gguf")
        write(path, "")
        return self.registry.add({"id": model_id, "name": model_id, "path": path, "files": [path], "arch": arch}, options)

    def check(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = adaptercheck.main(["llama", self.tree, self.bin], config=self.config, registry_file=os.path.join(self.data_dir, "registry.json"))
        return code, out.getvalue()


class LlamaTest(LlamaBase):
    def test_a_help_that_lists_every_flag_and_a_table_that_names_every_architecture_pass(self):
        code, text = self.check()
        self.assertEqual(code, 0, text)
        self.assertIn("qwen", text)
        self.assertIn("deepseek", text)

    def test_adaptercheck_llama_needs_every_flag_in_help(self):
        """The flags of the launch argv of each registered llama model, with the options the registry holds for it and the configured extra arguments of its engine."""
        for flag, model in (("--n-cpu-moe", "deepseek"), ("-ub", "qwen"), ("--spec-draft-n-max", "qwen"), ("--device", "qwen"), ("-ctk", "qwen")):
            with self.subTest(flag=flag):
                self.write_server("".join(line + "\n" for line in HELP.splitlines() if not line.startswith(flag + ",") and not line.startswith(flag + " ")))
                code, text = self.check()
                self.assertEqual(code, 1, text)
                self.assertIn(flag, text)
                self.assertIn(model, text)
        self.write_server(HELP)
        self.assertEqual(self.check()[0], 0)

    def test_the_flags_of_a_drafter_the_registry_names_are_checked_without_the_drafter_file(self):
        self.register("drafted", "qwen35", {"engine": "llama-hip", "options": {"max_context": 4096, "spec": 3, "drafter": "dflash2"}})
        self.write_server("".join(line + "\n" for line in HELP.splitlines() if not line.startswith("-md,")))
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("-md", text)
        self.assertIn("drafted", text)

    def test_the_flags_of_the_patch_of_a_start_are_checked_for_its_model_alone(self):
        """The launcher lays the `config_patch` of an adopted start over its configuration for the starts of that model: its flags are in that launch, which the new server has to list,
        and in no other."""
        self.register("patched", "qwen35", {"engine": "llama-vulkan", "options": {"max_context": 4096}, "config_patch": {"llama": {"llama-vulkan": {"extra_args": ["--new-switch", "1"]}}}})
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("`llama-server --help` does not list the flag --new-switch, which the launcher passes: model patched (llama-vulkan)\n", text)
        self.write_server(HELP + "--new-switch N                          a switch of the test\n")
        self.assertEqual(self.check()[0], 0)

    def test_a_patch_that_the_launcher_refuses_fails_the_check_naming_the_model(self):
        self.register("odd", "qwen35")
        for patch, why in (("--jinja", "config_patch must be an object or null, got str"), ({"strata_q4": {"spec": 4}}, "config_patch key 'strata_q4' is refused"),
                           ({"llama": {"llama-vulkan": {"kv_type": "q3_9"}}}, "llama-vulkan kv_type must be one of")):
            with self.subTest(patch=patch):
                self.registry.set_start("odd", {"engine": "llama-vulkan", "options": {"max_context": 4096}, "config_patch": patch})
                code, text = self.check()
                self.assertEqual(code, 1, text)
                self.assertRegex(text, r"model odd \(llama-vulkan\): the launcher cannot build its launch \(.*%s" % re.escape(why))

    def test_the_flags_every_launch_has_are_checked_with_no_registered_model_too(self):
        for model in ("qwen", "deepseek"):
            self.registry.remove(model)
        self.write_server("".join(line + "\n" for line in HELP.splitlines() if not line.startswith("--jinja")))
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("--jinja", text)
        self.write_server(HELP)
        self.assertEqual(self.check()[0], 0)

    def test_a_model_that_runs_on_another_engine_or_has_no_start_is_not_a_llama_model(self):
        self.register("other", "qwen4exp", {"engine": "strata-q4", "options": {"max_context": 524288}})
        self.register("plain", "plainarch")  # neither of the two architectures is in the table
        self.assertEqual(self.check()[0], 0)

    def test_adaptercheck_llama_needs_the_architecture(self):
        self.write_tree("qwen35")
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("deepseek41", text)
        self.assertIn("deepseek", text)
        self.assertNotIn("qwen35", text)  # the one that is there is not named
        write(os.path.join(self.tree, "src", "llama-arch.cpp"), "// the table moved to another file\n")
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("lists no architecture", text)
        os.unlink(os.path.join(self.tree, "src", "llama-arch.cpp"))
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("llama-arch.cpp", text)

    def test_a_llama_model_whose_file_is_gone_is_skipped_and_named_and_the_registry_is_not_written(self):
        """A model that was deleted but is still in the registry cannot be started: its architecture is not required of the new commit, and nothing is written to the registry."""
        self.register("deleted", "ghost-arch", {"engine": "llama-vulkan", "options": {"max_context": 4096}})
        os.unlink(os.path.join(self.scratch, "models", "deleted.gguf"))
        registry_file = os.path.join(self.data_dir, "registry.json")
        before = (read_bytes(registry_file), sorted(os.walk(self.data_dir)))
        code, text = self.check()
        self.assertEqual(code, 0, text)
        self.assertRegex(text, r"skipped model deleted: the model's file .*deleted.gguf is not there")
        self.assertNotIn("ghost-arch", text)
        self.assertEqual((read_bytes(registry_file), sorted(os.walk(self.data_dir))), before)

    def test_a_server_that_cannot_print_its_help_fails_the_check(self):
        self.write_server("nothing useful\n", exit_code=3)
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("llama-server", text)
        os.unlink(os.path.join(self.bin, "llama-server"))
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("llama-server", text)

    def test_options_the_adapter_refuses_fail_the_check_naming_the_model(self):
        self.register("odd", "qwen35", {"engine": "llama-vulkan", "options": {"nosuch": 1}})
        code, text = self.check()
        self.assertEqual(code, 1, text)
        self.assertIn("odd", text)
        self.assertIn("nosuch", text)


class LlamaFamiliesTest(LlamaBase):
    """The llama.cpp families are checked apart: each on the engines and the registered models of its own, against its own tree and its own `llama-server`."""

    def setUp(self):
        super().setUp()
        for number, (vulkan, hip) in enumerate((("llama-next-vulkan", "llama-next-hip"), ("llama-fm-vulkan", "llama-fm-hip")), 1):
            for name, like in ((vulkan, "llama-vulkan"), (hip, "llama-hip")):
                self.config["llama"][name] = {**self.config["llama"][like], "port_base": self.config["llama"][like]["port_base"] + 60 * number}
        real = adaptercheck.engines.from_config

        def from_config(config):
            # the adapters of the six engines whatever `firemine.engines.llama.FLAVOURS` lists: the check is of overgear's own choice of the family's engines
            found = real(config)
            for name in trees.LLAMA_ENGINES:
                entry = config["llama"][name]
                found.setdefault(name, adaptercheck.engines.LlamaAdapter(name, entry["server_bin"], entry["extra_args"], entry["port_base"], entry["kv_type"], entry["env"]))
            return found

        patcher = mock.patch.object(adaptercheck.engines, "from_config", from_config)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.register("nano", "nemochonk", {"engine": "llama-next-hip", "options": {"max_context": 8192, "spec": 1}})

    def check_family(self, family):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = adaptercheck.main([family, self.tree, self.bin], config=self.config, registry_file=os.path.join(self.data_dir, "registry.json"))
        return code, out.getvalue()

    def test_the_families_and_their_engines(self):
        self.assertEqual(adaptercheck.FAMILIES, ("llama", "llama-next", "llama-fm", "strata", "strata-q4", "strata-nemochonk"))
        self.assertEqual({family: adaptercheck.FAMILY_ENGINES[family] for family in ("llama", "llama-next", "llama-fm")},
                         {"llama": ("llama-vulkan", "llama-hip"), "llama-next": ("llama-next-vulkan", "llama-next-hip"), "llama-fm": ("llama-fm-vulkan", "llama-fm-hip")})

    def test_each_family_is_checked_on_the_models_and_the_table_of_its_own(self):
        self.write_tree("nemochonk")  # the tree of a llama-next variant: it reads Nano, and the models of the first llama.cpp are not its models
        code, text = self.check_family("llama-next")
        self.assertEqual(code, 0, text)
        self.assertIn("model nano: architecture nemochonk", text)
        self.assertNotIn("qwen", text)
        self.assertNotIn("deepseek", text)
        self.write_tree("qwen35", "deepseek41")  # the tree of a variant of the first one: it does not read Nano, which is not its model
        code, text = self.check_family("llama")
        self.assertEqual(code, 0, text)
        self.assertNotIn("nano", text)
        self.assertEqual(self.check_family("llama")[0], 0)

    def test_a_tree_that_lacks_the_architecture_of_a_model_of_its_family_fails_only_that_family(self):
        self.write_tree("qwen35", "deepseek41")
        code, text = self.check_family("llama-next")
        self.assertEqual(code, 1, text)
        self.assertIn("architecture nemochonk of model nano", text)
        self.assertEqual(self.check_family("llama")[0], 0)

    def test_the_flags_of_each_family_are_those_of_its_own_engines(self):
        self.write_tree("nemochonk", "qwen35", "deepseek41")
        self.write_server("".join(line + "\n" for line in HELP.splitlines() if not line.startswith("--jinja")))
        for family, own, other in (("llama", "llama-vulkan", "llama-next-vulkan"), ("llama-next", "llama-next-vulkan", "llama-vulkan")):
            with self.subTest(family=family):
                code, text = self.check_family(family)
                self.assertEqual(code, 1, text)
                self.assertIn("the flags every start of %s has" % own, text)
                self.assertNotIn(other, text)

    def test_a_model_adopted_on_llama_next_vulkan_is_not_the_first_families_and_the_reverse(self):
        self.register("nano-vulkan", "nemochonk", {"engine": "llama-next-vulkan", "options": {"max_context": 8192}})
        self.write_tree("qwen35", "deepseek41")  # a pin bump of the first llama.cpp: its tree does not read Nano, and Nano does not run there
        code, text = self.check_family("llama")
        self.assertEqual(code, 0, text)
        self.assertNotIn("nano", text)
        self.assertNotIn("nemochonk", text)
        self.write_tree("nemochonk")  # a pin bump of the second: the models of the first are not its models
        code, text = self.check_family("llama-next")
        self.assertEqual(code, 0, text)
        self.assertIn("model nano-vulkan: architecture nemochonk", text)
        self.assertNotIn("qwen", text)
        self.assertNotIn("deepseek", text)
        self.write_tree("qwen35")  # and a tree of the second that lost Nano fails the second family, for both of its engines' models
        code, text = self.check_family("llama-next")
        self.assertEqual(code, 1, text)
        self.assertIn("architecture nemochonk of model nano-vulkan", text)
        self.assertRegex(text, r"architecture nemochonk of model nano(?!-)")

    def test_what_overgear_wrote_is_looked_for_in_its_own_table(self):
        """A tree of `llama-fm` has llama.cpp's table and, beside it, the one of the architectures that overgear wrote: its build is for these alone, so a model is read when it is there."""
        self.register("own", "fm-composed", {"engine": "llama-fm-vulkan", "options": {"max_context": 8192}})
        self.write_tree("nemochonk", "fm-composed")  # llama.cpp's own table is not the one that is read
        write(os.path.join(self.tree, "src", "models", "fm-archs.def"), '// ID, name, class\nFM_ARCH(FM_COMPOSED, "fm-composed", llama_model_fm_composed)\n')
        code, text = self.check_family("llama-fm")
        self.assertEqual(code, 0, text)
        self.assertIn("model own: architecture fm-composed", text)
        self.assertNotIn("nano", text)
        write(os.path.join(self.tree, "src", "models", "fm-archs.def"), 'FM_ARCH(FM_ERGO, "fm-ergo", llama_model_fm_ergo)\n')
        code, text = self.check_family("llama-fm")
        self.assertEqual(code, 1, text)
        self.assertIn("src/models/fm-archs.def of the new commit has no entry for the architecture fm-composed of model own", text)
        write(os.path.join(self.tree, "src", "models", "fm-archs.def"), "\n")
        code, text = self.check_family("llama-fm")
        self.assertEqual(code, 1, text)
        self.assertIn('src/models/fm-archs.def lists no architecture in the form `FM_ARCH(ID, "fm-...", class)`: the table moved', text)

    def test_a_model_of_llama_next_with_options_that_the_adapter_refuses_names_it(self):
        self.write_tree("nemochonk")
        self.register("odd", "nemochonk", {"engine": "llama-next-vulkan", "options": {"nosuch": 1}})
        code, text = self.check_family("llama-next")
        self.assertEqual(code, 1, text)
        self.assertIn("odd", text)

    def test_the_command_line_takes_the_family_of_llama_next_and_no_other_name(self):
        self.write_tree("nemochonk")
        self.assertEqual(self.check_family("llama-next")[0], 0)
        for name in ("nosuch", "llama-vulkan", "llama-next-vulkan"):  # an engine is not a family
            with self.subTest(name=name), self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
                adaptercheck.main([name, self.tree, self.bin])
            self.assertEqual(caught.exception.code, 2)


class GroupsTest(unittest.TestCase):
    def test_a_word_is_split_at_its_first_equals_sign(self):
        self.assertEqual(adaptercheck._groups(["--a=1", "--b", "2", "--c=x=y", "--d=", "word"]),
                         {"--a": [("1",)], "--b": [("2",)], "--c": [("x=y",)], "--d": [("", "word")]})
        self.assertEqual(adaptercheck._groups(["--a=1"]), adaptercheck._groups(["--a", "1"]))
        self.assertEqual(adaptercheck._groups(["first", "key=value", "-1"]), {"": [("first", "key=value", "-1")]})  # a value with an `=` is a value, and `-1` too

    def test_a_dropped_flag_equals_value_is_reported_as_that_flag(self):
        problems = adaptercheck.compare_args(["--x", "--a=1"], ["--x"])
        self.assertEqual(problems, ["the flag --a (1) is passed by the pinned server and not by the new one: dropped or renamed"])
        self.assertEqual(adaptercheck.compare_args(["--a=1"], ["--a=2"]), ["the flag --a changes: the pinned server passes 1, the new one 2"])
        self.assertEqual(adaptercheck.compare_args(["--a=1"], ["--a", "1"]), [])


class HelpFlagsTest(unittest.TestCase):
    def test_the_flags_are_the_first_column_of_a_row_with_their_aliases(self):
        found = adaptercheck.help_flags(HELP)
        for flag in ("-h", "--help", "--usage", "-m", "--model", "-ngl", "--gpu-layers", "--n-gpu-layers", "-fa", "--n-cpu-moe", "--no-jinja", "--jinja", "-ctvd"):
            self.assertIn(flag, found)
        for word in ("FNAME", "N", "default", "512", "[on|off|auto]", "--ctx-size-x", "-c-"):
            self.assertNotIn(word, found)

    def test_a_flag_that_is_only_in_the_text_of_a_row_is_not_listed(self):
        found = adaptercheck.help_flags("-c,    --ctx-size N                     size of the prompt context (see also --ubatch-size and -ngl)\n")
        self.assertEqual(sorted(found), ["--ctx-size", "-c"])

    def test_the_flags_of_an_argv_are_the_words_that_name_one_and_not_the_values(self):
        argv = ["--model", "/m/x.gguf", "--alias", "m", "-ngl", "-1", "-c", "4096", "--device", "Vulkan0", "-fa", "on", "--no-mmap"]
        self.assertEqual(adaptercheck.argv_flags(argv), ["--model", "--alias", "-ngl", "-c", "--device", "-fa", "--no-mmap"])


if __name__ == "__main__":
    unittest.main()
