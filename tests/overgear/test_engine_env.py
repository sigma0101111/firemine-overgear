"""Every program of a llama.cpp build that overgear starts on the card has the variables that the launcher starts the engine of that build with (`firemine.engines.llama.LlamaAdapter.build_env`): the card by its address
and the queue that Vulkan computes on. Four versions of a patch were measured on another queue than the launcher's, because the script that started them did not set it (found 2026-12-29).

An arm and the numerics take them from the launch that the adapter makes, a check of a code job from the adapter itself. The table below is where overgear starts a program of llama.cpp at all: one more place fails the
test until somebody has written down where its variables come from."""

from __future__ import annotations

import ast
import os
import re
import unittest
from unittest import mock

from firemine import config as firemine_config, engines, hardware
from overgear import arms, numerics, trees

PACKAGE = os.path.join(trees.REPO_ROOT, "overgear")
GPUS = [{"index": 0, "pci": "0000:03:00.0"}]
VULKAN = {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "DRI_PRIME": "pci-0000_03_00_0!"}

# The functions that start a process and name a program of llama.cpp, and why each needs no variable of the launcher or where it has them.
STARTS = {"adaptercheck._server_help": "asks for `--help`: no device is opened",
          "flags.help_text": "asks for `--help`, with every GPU hidden",
          "archfile.smaller": "`llama-quantize`, which computes on the processor",
          "judge.tokens.ask": "`--device none`",
          "numerics._compile_tool": "the compiler of `ref_tool`",
          "numerics.make_ids": "the processor: its callers give `CPU_ONLY_ENV`",
          "steps._ask": "the launch that the adapter made",
          "numerics.run_ref_tool": "the processor with `CPU_ONLY_ENV`, the card with what `numerics.ref_args` takes from the planned launch"}
_PROGRAM = re.compile(r"llama-server|llama-bench|llama-quantize|llama-tokenize|server_bin|ref_tool|test-backend-ops|cpu_server_argv")


def _modules():
    """(`the module's name in overgear`, its source, its tree) of every module of overgear."""
    for folder, _, names in os.walk(PACKAGE):
        for name in sorted(names):
            if name.endswith(".py"):
                path = os.path.join(folder, name)
                with open(path, encoding="utf-8") as stream:
                    source = stream.read()
                yield os.path.relpath(path, PACKAGE)[:-3].replace(os.sep, "."), source, ast.parse(source)


def _called(node: ast.AST, *names: str) -> list:
    """The calls under `node` of a function whose name, or whose attribute's, is one of `names`."""
    return [call for call in ast.walk(node) if isinstance(call, ast.Call) and (getattr(call.func, "attr", None) in names or getattr(call.func, "id", None) in names)]


class EngineEnvTest(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(hardware, "gpus", return_value=GPUS)
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_places_that_start_a_program_of_llama_cpp_are_known(self):
        found = set()
        for module, source, tree in _modules():
            for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
                starts = [call for call in _called(function, "Popen", "run") if isinstance(call.func, ast.Attribute) and getattr(call.func.value, "id", None) == "subprocess"]
                if starts and _PROGRAM.search(ast.get_source_segment(source, function)):
                    found.add(f"{module}.{function.name}")
        self.assertEqual(found, set(STARTS), "a program of llama.cpp that is started on the card takes its variables from `LlamaAdapter.build_env` (or from a launch that the adapter made)")

    def test_the_reference_tool_runs_on_the_card_with_the_variables_of_a_launch(self):
        seen = {"cpu": set(), "gpu": set()}
        for module, source, tree in _modules():
            for call in _called(tree, "run_ref_tool"):
                asked, env = (ast.get_source_segment(source, call.args[index]) for index in (1, 2))
                [device] = re.findall(r'"--dev", "(\w+)"', asked)
                seen[device].add((module, env.removeprefix("numerics.")))
        self.assertEqual({env for _, env in seen["cpu"]}, {"CPU_ONLY_ENV"})
        self.assertEqual(seen["gpu"], {("numerics", 'tool_env(entry["env"])'), ("deep", 'run["env"]'), ("archfile", "env")})  # each the second of what `ref_args` gave

    def test_an_arm_and_the_numerics_have_the_variables_of_the_launchers_engine(self):
        config = firemine_config.defaults()
        model = {"id": "m-1", "path": "/models/m.gguf", "descriptor": {}}
        for engine, (_, flavour) in trees.LLAMA_ENGINES.items():
            with self.subTest(engine):
                launch = engines.from_config(arms.patch_config(config, {"llama": {engine: {"server_bin": "/variant/bin/llama-server"}}}))[engine].build_launch(model, {}, 18111)  # as a variant's arm
                expected = VULKAN if flavour == "vulkan" else {}
                self.assertEqual({name: launch.env[name] for name in expected}, expected)
                planned = {"argv": launch.argv, "env_set": launch.env_set}
                self.assertEqual(numerics.ref_args(planned, planned)[1], expected)
                spec = arms.ArmSpec(name="new", model_id="m-1", engine=engine, options={}, extra_argv=[], env={}, workloads=[], variant="v1")
                self.assertEqual(numerics._plan_entry(spec, planned, planned)["env"], {**expected, "LD_LIBRARY_PATH": "/variant/bin"})


if __name__ == "__main__":
    unittest.main()
