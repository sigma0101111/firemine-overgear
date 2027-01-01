"""Tests of `steps`: in how large steps a prompt can be read while the context in use is short.

What an engine would reserve is the test's (`StepsBase.ask`), read from the launch that the launcher's adapter makes; the registry, the matrix and the hold of the card are the real ones, on the fake machine of the other
tests, where no launcher answers. The starts of `_ask` are of a script that writes the lines of a real log."""

from __future__ import annotations

import os
import re
import unittest
from unittest import mock

from firemine import cli as firemine_cli
from firemine.engines.llama import LlamaAdapter
from firemine.registry import Registry
from overgear import arms, campaign, gate, launcher, paths, series, steps

from tests.launcher import fixtures

from . import fast
from .documents import section
from .test_memfit import MIB, MeasureBase
from .test_series import read_json

CONTEXT = 1048576
CELLS = CONTEXT // 64  # the grid of that context
# llama.cpp at `-lv 4`, DeepSeek V4.1 Flash with a step of 1,024 tokens at 262,144 cells (llama-vulkan, 2026-12-28): what it would reserve, and the table once more when the engine ends
LOG = """0.00.395.548 I common_memory_breakdown_print: | memory breakdown [MiB]                  | total    free      self    model   context   compute    unaccounted |
0.00.395.552 I common_memory_breakdown_print: |   - Vulkan0 (RX 7900 XTX (RADV NAVI31)) | 24560 = 23501 + ( 10343 =   6301 +     279 +    3762) +       -9285 |
0.00.395.552 I common_memory_breakdown_print: |   - Host                                |                  216866 = 215879 +       0 +     986                |
"""
AT_THE_END = "0.36.005.259 I common_memory_breakdown_print: |   - Vulkan0 (RX 7900 XTX (RADV NAVI31)) | 24560 = 13000 + ( 11000 =   6301 +     280 +    4419) +         560 |\n"
# A llama-server that writes its arguments, two of its variables and the lines of the file beside it, and then loads for ever, or ends when there is no such file.
ENGINE = """import os, sys, time
print("ARGV", *sys.argv[1:], "ENV", os.environ.get("GGML_VK_ALLOW_GRAPHICS_QUEUE"), os.environ.get("LLAMA_UBATCH_SHORT"), "PID", os.getpid(), flush=True)
try:
    with open(os.path.join(os.path.dirname(__file__), "says")) as stream:
        print(stream.read(), end="", flush=True)
except OSError:
    sys.exit("error: unknown model architecture")
time.sleep(%d)
""" % fast.LIVES_S


class StepsBase(MeasureBase):
    def setUp(self):
        super().setUp()
        self.models = os.path.join(self.work, "models")  # not beside the fake llama-server, whose whole folder is its identity: a file of many GB of nothing
        os.makedirs(self.models)
        self.launches = []
        self.compute = lambda step, cells: 100 + step * cells // (1 << 18)  # MiB: a line, as if every buffer were a mask of the context
        self.context_mib = lambda cells, short: 500  # of the K/V cache, by the cells and the larger steps

    def hybrid(self, name: str = "Hybrid-Q4_K_M.gguf", experts: str | None = None) -> str:
        return self.add(fixtures.hybrid_gguf(self.models, name, experts))

    def ask(self, launch, log: str) -> steps.Reading:
        value = lambda flag, default: int(launch.argv[launch.argv.index(flag) + 1]) if flag in launch.argv else default  # noqa: E731
        step, cells, short = value("-ub", 512), value("-c", 0), launch.env_set.get("LLAMA_UBATCH_SHORT", "")
        self.launches.append((step, cells, short))
        return steps.Reading(self.context_mib(cells, short), self.compute(step, cells))

    def measure_steps(self, model: str, context: int = CONTEXT, **more) -> dict:
        document = steps.measure(model, "llama-vulkan", context, self.cfg, root=self.root, note=self.notes.append, **{"ask": self.ask, **more})
        self.assertEqual(read_json(os.path.join(paths.lab_root(), "memory", document["id"], steps.FILE)), document)
        self.assertIn(document["figures"], self.registry().steps(model)["llama-vulkan"])
        return document


class ReadLogTest(StepsBase):
    def read(self, text: str) -> steps.Reading | None:
        path = os.path.join(self.work, "engine.log")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(text)
        return steps.read_log(path)

    def test_the_first_line_of_the_card_is_what_it_would_reserve(self):
        self.assertEqual(self.read("0.00.058.888 I srv  llama_server: initializing ...\n" + LOG + AT_THE_END), steps.Reading(279, 3762))

    def test_the_host_and_the_headings_are_no_card(self):
        self.assertIsNone(self.read("".join(line for line in LOG.splitlines(True) if "Vulkan0" not in line)))
        self.assertIsNone(self.read(""))


class MeasureTest(StepsBase):
    def test_each_step_has_the_cells_up_to_which_it_needs_less_than_the_reserve(self):
        model = self.hybrid()
        document = self.measure_steps(model)
        # 2148 MiB are reserved for 512 tokens at the whole context: 1024 tokens take as much at half of it and 2048 at a quarter, which are left out
        self.assertEqual(document["figures"]["steps"], [[1024, 31 * CELLS], [2048, 15 * CELLS]])
        self.assertEqual({key: document["figures"][key] for key in ("kv_bytes", "ubatch", "experts_on_host", "context", "reserved_mib", "adds_mib")},
                         {"kv_bytes": 2.0, "ubatch": 512, "experts_on_host": False, "context": CONTEXT, "reserved_mib": 2148, "adds_mib": 0})
        whole = "1024:%d,2048:%d" % (31 * CELLS, 15 * CELLS)
        self.assertEqual(self.launches, [(512, CONTEXT, ""), *((1024, n * CELLS, "") for n in range(1, 33)), *((2048, n * CELLS, "") for n in range(1, 17)), (512, CONTEXT, whole)])
        self.assertEqual([(each["step"], each["cells"], each["short_ubatch"]) for each in document["readings"]], self.launches)

    def test_a_step_that_fits_again_after_it_did_not_is_not_believed(self):
        """What the buffers need is no line: DeepSeek takes less at 327,680 cells than at 262,144. Up to its last cell a step always fitted."""
        model, line = self.hybrid(), self.compute
        self.compute = lambda step, cells: 5000 if (step, cells) == (1024, 3 * CELLS) else 50 if (step, cells) == (1024, 2 * CELLS) else line(step, cells)
        self.assertEqual(self.measure_steps(model)["figures"]["steps"], [[1024, 2 * CELLS], [2048, 15 * CELLS]])

    def test_a_step_that_takes_as_much_does_not_fit(self):
        """The MiB of the log are cut: of two that read alike either may be the larger."""
        model = self.hybrid()
        self.compute = lambda step, cells: 2000 if step == 512 or cells > CELLS else 1999
        self.assertEqual(self.measure_steps(model)["figures"]["steps"], [[1024, CELLS], [2048, CELLS]])

    def test_a_model_with_no_larger_step_is_measured_too(self):
        model = self.hybrid()
        self.compute = lambda step, cells: 100 * step
        document = self.measure_steps(model)
        self.assertEqual((document["figures"]["steps"], self.launches), ([], [(512, CONTEXT, ""), (1024, CELLS, "")]))  # a step twice as large needs no less
        spec = arms.ArmSpec("base", model, "llama-vulkan", {"max_context": CONTEXT}, [], {}, [])
        self.assertFalse(steps.needed(firemine_cli.local_app(self.cfg), spec))

    def test_a_step_that_makes_the_cache_grow_is_left_out(self):
        """A sliding window has the cells of a step beside its own, for every layer."""
        model = self.hybrid()
        self.context_mib = lambda cells, short: 500 + (40 if "1024:" in short else 0) + (200 if "2048:" in short else 0)
        document = self.measure_steps(model)
        self.assertEqual((document["figures"]["steps"], document["figures"]["adds_mib"]), ([[1024, 31 * CELLS]], 40))
        self.assertEqual([short.count(":") for _, _, short in self.launches[-2:]], [2, 1])
        self.context_mib = lambda cells, short: 500 + 100 * bool(short)
        document = self.measure_steps(model)
        self.assertEqual((document["figures"]["steps"], document["figures"]["adds_mib"]), ([], 0))

    def test_the_starts_are_those_of_the_launcher_and_its_row_has_the_steps_then(self):
        """Experts that the card has no room for stay in the RAM at every start, as many as at the whole context."""
        model, layers, real = self.hybrid("large.gguf", "F16"), [], self.ask

        def ask(launch, log):
            layers.append(launch.argv[launch.argv.index("--n-cpu-moe") + 1])
            return real(launch, log)

        self.assertNotIn("short_ubatch", self.row(model, CONTEXT)["config"])
        figures = self.measure_steps(model, ask=ask)["figures"]
        row = self.row(model, CONTEXT)["config"]
        self.assertEqual((set(layers), figures["experts_on_host"]), ({str(row["cpu_moe_layers"])}, True))
        self.assertEqual(row["short_ubatch"], "1024:%d,2048:%d" % (31 * CELLS, 15 * CELLS))
        # a second measure asks for the reserve without the steps that the row has by now
        self.launches.clear()
        self.measure_steps(model)
        self.assertEqual(self.launches[0], (512, CONTEXT, ""))

    def test_the_start_is_planned_on_a_card_that_nobody_else_holds(self):
        """The figures are kept for this build, and the launcher makes its start on a free card: beside another program it would keep in the RAM experts that have their room on the card."""
        model = self.hybrid("whole.gguf", "Q8_0")
        self.write_vram(18000 * MIB)
        self.assertGreater(self.row(model, CONTEXT)["config"]["cpu_moe_layers"], 0)

        def note(text):
            if text.startswith("waiting for the card to be free"):
                self.assertEqual(self.launches, [])
                self.write_vram(self.OTHERS)

        figures = steps.measure(model, "llama-vulkan", CONTEXT, self.cfg, root=self.root, note=note, ask=self.ask)["figures"]
        self.assertFalse(figures["experts_on_host"])
        self.write_vram(18000 * MIB)
        with self.assertRaisesRegex(gate.GateError, "card not free after"):
            steps.measure(model, "llama-vulkan", CONTEXT, self.cfg, root=self.root, note=self.notes.append, ask=self.ask)
        self.assertEqual(self.registry().steps(model), {"llama-vulkan": [figures]})

    def test_an_engine_without_the_patch_is_refused_before_the_card_is_asked_for(self):
        model = self.hybrid()
        self.cfg["llama"]["llama-hip"]["patched"] = False
        with mock.patch.object(series, "hold_gpu", side_effect=AssertionError("the card was asked for")):
            for engine in ("llama-next-vulkan", "llama-hip", "strata", "none"):
                with self.subTest(engine), self.assertRaisesRegex(steps.StepsError, "%s is no build of llama.cpp with firemine's patches" % engine):
                    steps.measure(model, engine, CONTEXT, self.cfg, root=self.root, ask=self.ask)

    def test_a_reservation_that_is_lost_ends_it_and_nothing_is_kept(self):
        model, lost = self.hybrid(), iter([None, None, launcher.LauncherError(409, "reservation_lost", "it is gone")])
        with mock.patch.object(launcher, "check_held", side_effect=lost), self.assertRaisesRegex(launcher.LauncherError, "it is gone"):
            steps.measure(model, "llama-vulkan", CONTEXT, self.cfg, root=self.root, note=self.notes.append, ask=self.ask)
        self.assertEqual((len(self.launches), self.registry().steps(model)), (2, {}))

    def test_the_file_is_written_before_the_launcher_has_the_figures(self):
        model = self.hybrid()

        def killed(registry, model_id, engine, figures):
            self.assertEqual(read_json(os.path.join(paths.lab_root(), "memory", "m1", steps.FILE))["figures"], figures)
            raise SystemExit(143)

        with mock.patch.object(Registry, "set_steps", killed), self.assertRaises(SystemExit):
            self.measure_steps(model)
        self.assertEqual(self.registry().steps(model), {})


class NeededTest(StepsBase):
    def test_what_needs_measuring(self):
        model = self.hybrid()
        app = lambda: firemine_cli.local_app(self.cfg)  # noqa: E731
        spec = lambda engine="llama-vulkan", options=None, **more: arms.ArmSpec("base", model, engine, {"max_context": CONTEXT} if options is None else options, [], {}, [], **more)  # noqa: E731
        self.assertTrue(steps.needed(app(), spec()))
        for what, other in (("a build without the patches", spec("llama-next-vulkan")), ("no llama.cpp", spec("strata")), ("a variant", spec(variant="v1")), ("a patch of the configuration", spec(config_patch={"llama": {}})),
                            ("a micro-batch of its own", spec(options={"max_context": CONTEXT, "ubatch": 256})), ("no context", spec(options={}))):
            with self.subTest(what):
                self.assertFalse(steps.needed(app(), other))
        figures = self.measure_steps(model)["figures"]
        self.assertFalse(steps.needed(app(), spec()))
        self.assertTrue(steps.needed(app(), spec(options={"max_context": CONTEXT // 2})))
        self.registry().set_steps(model, "llama-vulkan", {**figures, "build": "the one before"})
        self.assertTrue(steps.needed(app(), spec()))

    def test_a_start_with_another_drafter_is_measured_by_itself(self):
        """The compute buffers of the model hold what a drafter file reads of its layers."""
        model = self.hybrid()
        app = lambda: firemine_cli.local_app(self.cfg)  # noqa: E731
        without, default = ({"max_context": CONTEXT, **more} for more in ({"spec": 0}, {}))
        need = lambda options: steps.needed(app(), arms.ArmSpec("base", model, "llama-vulkan", options, [], {}, []))  # noqa: E731
        self.assertEqual((steps.drafter_asked(without), steps.drafter_asked(default), steps.drafter_asked({"drafter": "dspark"})), ("none", None, "dspark"))
        self.measure_steps(model)
        self.assertEqual((need(default), need(without)), (False, False))  # the model has nothing to draft with
        with mock.patch.object(LlamaAdapter, "drafter_of", lambda adapter, descriptor, options: None if options.get("spec") == 0 else "dspark"):
            self.assertEqual((need(default), need(without)), (True, False))


class AskTest(StepsBase):
    """The real starts, of a script in the place of llama-server."""

    def setUp(self):
        super().setUp()
        directory = os.path.join(self.work, "server")
        os.makedirs(directory)
        self.says, program = os.path.join(directory, "says"), os.path.join(directory, "engine.py")
        with open(program, "w", encoding="utf-8") as stream:
            stream.write(ENGINE)
        self.cfg["llama"]["llama-vulkan"].update(server_bin=self.script("llama-server", program), env={"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"})
        self.log = os.path.join(self.work, "engine.log")

    def launch(self):
        adapter = firemine_cli.local_app(self.cfg).adapters["llama-vulkan"]
        return adapter.build_launch({"path": self.model, "id": "m", "descriptor": self.descriptor(self.model_id)}, {"max_context": 8192, "short_ubatch": "1024:4096"}, 1)

    def test_an_engine_is_stopped_as_soon_as_it_says_it(self):
        with open(self.says, "w", encoding="utf-8") as stream:
            stream.write(LOG)
        self.assertEqual(steps._ask(self.launch(), self.log), steps.Reading(279, 3762))
        with open(self.log, encoding="utf-8") as stream:
            first = stream.readline()
        self.assertRegex(first, r"^ARGV .* -c 8192 .*-lv 4 ENV 1 1024:4096 PID \d+$")
        with self.assertRaises(ProcessLookupError):
            os.kill(int(first.split()[-1]), 0)

    def test_an_engine_that_ends_without_it_is_an_error_with_its_words(self):
        with self.assertRaisesRegex(steps.StepsError, "did not say what it would reserve on the card: error: unknown model architecture"):
            steps._ask(self.launch(), self.log)

    def test_an_engine_that_never_says_it_is_stopped(self):
        with open(self.says, "w", encoding="utf-8") as stream:
            stream.write("loading\n")
        with mock.patch.object(steps, "TIMEOUT_S", 0.0), self.assertRaisesRegex(steps.StepsError, "did not say"):
            steps._ask(self.launch(), self.log)


class CommandTest(StepsBase):
    def command(self, *argv: str) -> tuple:
        with mock.patch.object(steps, "_ask", self.ask):
            return self.cli("steps", *argv, "--root", self.root)

    def test_the_command_says_the_steps_and_where_the_file_is(self):
        model = self.hybrid()
        code, out, err = self.command(model, "--engine", "llama-vulkan", "--context", str(CONTEXT))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("%s on llama-vulkan at %d tokens: 1024:%d,2048:%d (2148 MiB reserved, %d starts)\n" % (model, CONTEXT, 31 * CELLS, 15 * CELLS, len(self.launches)), out)
        self.assertEqual(read_json(re.search(r"^file: (.*)$", out, re.MULTILINE).group(1))["figures"], *self.registry().steps(model)["llama-vulkan"])
        self.compute = lambda step, cells: step
        self.assertIn("tokens: no larger step fits (512 MiB reserved, 2 starts)", self.command(model, "--engine", "llama-vulkan", "--context", str(CONTEXT))[1])

    def test_the_start_drafts_with_what_the_command_names(self):
        model, asked = self.hybrid(), []
        for words in ((), ("--drafter", "none"), ("--drafter", "dspark")):
            with mock.patch.object(arms, "_choose", side_effect=lambda app, spec, *rest, **more: asked.append(spec.options) or (_ for _ in ()).throw(arms.ArmError("enough"))):
                self.assertEqual(self.command(model, "--engine", "llama-vulkan", "--context", str(CONTEXT), *words)[0], 1)
        self.assertEqual(asked, [{"max_context": CONTEXT}, {"max_context": CONTEXT, "spec": 0}, {"max_context": CONTEXT, "drafter": "dspark"}])

    def test_what_it_refuses(self):
        model = self.hybrid()
        for said, argv, env in (("no usable registered model 'nobody'", ("nobody", "--engine", "llama-vulkan"), {}), ("firemine's patches", (model, "--engine", "strata"), {}), ("not built", (model, "--engine", "llama-hip"), {}),
                                ("drives", (model, "--engine", "llama-vulkan"), {"ANTHROPIC_MODEL": model}), ("the executor of `exec` may not run it", (model, "--engine", "llama-vulkan"), {campaign.ENV_EXECUTOR: "1"})):
            with self.subTest(said), mock.patch.dict(os.environ, env), mock.patch.object(series, "hold_gpu", side_effect=AssertionError("the card was asked for")):
                code, out, err = self.command(*argv, "--context", str(CONTEXT))
                self.assertEqual((code, out, self.launches), (1, "", []))
                self.assertRegex(err, "^overgear: .*%s.*\n$" % re.escape(said))
        self.assertFalse(os.path.exists(os.path.join(paths.lab_root(), "memory")))

    def test_the_documents_have_every_key(self):
        document = self.measure_steps(self.hybrid())
        for path, heading, keys in (("reference/machine.md", "STEPS.json", {*document, *document["readings"][0]}), ("../../docs/multi-engine.md", "Measured steps", {*document["figures"]})):
            told = section(path, heading)
            for key in keys:
                self.assertIn("`%s`" % key, told, path)


if __name__ == "__main__":
    unittest.main()
