"""Tests of `memfit`: the memory of a model that this machine never started, measured with real starts.

The card is the test's (`MeasureBase.runner`): a start holds the weights that its row left there, a fixed part, and so many bytes for each token of its context, and a card that is full spills into the PC's memory
as the Vulkan engine does, with a line in its log or without. The registry, the matrix and the plan of each start are the real ones, on the fake machine of the other tests; no launcher answers. One test starts the fake
engine of test_arms.py through `arms.run_arm`, as the command does."""

from __future__ import annotations

import contextlib
import math
import os
import re
import unittest
from unittest import mock

from firemine import classify, cli as firemine_cli, hardware
from firemine.registry import Registry
from overgear import arms, campaign, cli, gate, launcher, memfit, paths, series, workloads
from tests.launcher import fixtures

from .documents import section
from .test_gate import CARD_PCI, IGPU_PCI
from .test_series import SeriesBase, read_json

MIB, GIB = 1 << 20, 1 << 30
CONTEXT, HALF = 1048576, 524288
ENGINE = 4321  # the process of the engine, for the driver's records of it
FULL_CARD = "0.02.346.462 W ggml_vulkan: Failed to allocate pinned memory"
NO_ROOM = ["0.02.346.001 E ggml_backend_vk_buffer_type_alloc_buffer: failed to allocate Vulkan0 buffer of size 17179869184",
           "0.02.346.002 E llama_model_load: error loading model: unable to allocate Vulkan0 buffer", "0.02.346.010 E main: exiting due to model loading error"]
NOT_LOADED = ["0.00.412.100 I llama_model_loader: loaded meta data with 41 key-value pairs", "0.01.002.931 E llama_model_load: error loading model: done_getting_tensors: wrong number of tensors; expected 371, got 365",
              "0.01.002.940 E llama_model_load_from_file_impl: failed to load model", "0.01.003.002 E main: exiting due to model loading error"]
EXITED = "engine exited with code 1 before it was ready"


class MeasureBase(SeriesBase):
    CARD, OTHERS, LEFT = 24560 * MIB, 40 * MIB, 256 * MIB  # the card, what the desktop holds of it, and what a start leaves free
    FULL = CARD - 97 * MIB  # what the card shows when it had no room for all that an engine asked for: 23.885 GiB of Muse at 524,288 tokens and -ub 2048, with a part of its K/V in the PC's memory

    def setUp(self):
        super().setUp()
        self.others = self.OTHERS  # what the other programs hold now
        self.write_vram(self.others)
        self.per, self.beside = 4000, 512 * MIB  # what a token of context costs on this card, and what the engine holds beside the weights
        self.tells, self.buffer = True, 0  # whether the engine's log says that the card was full, and the size of the buffers that go to the PC's memory whole (0: just what does not fit)
        self.served = {}  # the context that the engine serves for one that is asked, when it is another
        self.ends = {}  # {context: (`failed` of the arm, the lines of the engine's log, whether it was ready)} of the starts that do not go well
        self.starts, self.asked = [], []  # (context, layers of experts in the RAM) of each start, and (bytes of the prompt, tokens of the answer) of each request

    def add(self, path: str) -> str:
        descriptor = classify.classify(path)
        self.registry().add(descriptor)
        return descriptor["id"]

    def registry(self) -> Registry:
        return Registry(self.cfg["data_dir"])

    def descriptor(self, model_id: str) -> dict:
        return self.registry().get(model_id)["descriptor"]

    def weights(self, model_id: str, layers: int = 0) -> int:
        """The bytes of the model's weights on the card with the experts of `layers` layers in the RAM (every model here has an output.weight: token_embd stays in the RAM)."""
        sizes = self.descriptor(model_id)["bytes"]
        return sizes["weights"] - sizes["token_embd"] - sum(sizes["experts_by_layer"][:layers])

    def row(self, model_id: str, context: int | None = None, engine: str = "llama-vulkan") -> dict:
        """The launcher's own row of the model: with the figures that its registry has."""
        reading = hardware.probe(self.root, rocm_path=self.cfg["rocm_path"])
        return firemine_cli.local_app(self.cfg).decide(self.descriptor(model_id), reading, context)["engines"][engine]

    def row_on_a_full_card(self, model_id: str, context: int | None) -> dict:
        """The launcher's row when the others leave of the card what the longest start of the model held and 256 MiB, and not a MiB more."""
        held = self.registry().measured(model_id)["llama-vulkan"]["holds"]["vram_bytes"]
        self.write_vram((self.CARD - self.LEFT - held) // MIB * MIB)
        try:
            return self.row(model_id, context)
        finally:
            self.write_vram(self.OTHERS)

    def warned(self, row: dict) -> list:
        """The codes of the row's warnings, without the two of every row on this machine (a display on the card, a build that lists no architectures)."""
        return [warning["code"] for warning in row["warnings"] if warning["code"] not in ("display_on_gpu", "architecture_unchecked")]

    def runner(self, spec, out_dir, session, measured) -> dict:
        """`arms.run_arm` on the card of the test: the launch is planned as the arm plans it, and `arm.json` and `engine.log` are where it writes them."""
        app = arms.arm_app(self.cfg, spec, os.path.join(self.work, "state"))
        entry, _, chosen, _ = arms._choose(app, spec, hardware.probe(self.root, rocm_path=self.cfg["rocm_path"]), False, measured)
        asked, layers = chosen["max_context"], chosen.get("cpu_moe_layers") or 0
        served = self.served.get(asked, asked)
        self.starts.append((asked, layers))
        need = self.weights(entry["id"], layers) + self.beside + int(self.per * served)
        over = max(0, self.others + need - self.CARD)
        self.away = math.ceil(over / self.buffer) * self.buffer if self.buffer else over + self.CARD - self.FULL if over else 0  # what of it is in the PC's memory
        self.shown = self.others + need - self.away
        failed, lines, ready = self.ends.get(asked, (None, [FULL_CARD] if over and self.tells else [], True))
        record = arms._new_result(spec, chosen, [], {}, "sha-of-the-build", False)
        record.update(vram_before=self.others, failed=failed, log_tail=lines)
        if ready:
            record.update(ready_s=12.5, vram_ready=self.shown - 64 * MIB, vram_peak=self.shown, engine_context={"asked": asked, "served": served, "source": "/props"})  # it grows with the first long prompt
            session(lambda prompt, max_tokens: self.asked.append((len(prompt.encode()), max_tokens)))
        directory = os.path.join(out_dir, spec.name)
        os.makedirs(directory)
        with open(os.path.join(directory, "engine.log"), "w", encoding="utf-8") as stream:
            stream.write("".join(line + "\n" for line in ["0.00.058.888 I srv  llama_server: initializing ...", *lines]))
        memfit.fsio.write_json(os.path.join(directory, "arm.json"), record)
        return record

    def measure(self, model_id: str, *contexts: int, engine: str = "llama-vulkan") -> dict:
        document = memfit.measure(model_id, engine, list(contexts or (CONTEXT, HALF)), self.cfg, root=self.root, note=self.notes.append, runner=self.runner)
        self.assertEqual(read_json(self.file_of(document)), document)
        return document

    def file_of(self, document: dict) -> str:
        return os.path.join(paths.lab_root(), "memory", document["id"], "MEMFIT.json")

    def contexts(self, document: dict) -> list:
        return [start["context"] for start in document["starts"]]

    def command(self, *argv: str) -> tuple:
        """The command, whose starts are on the card of the test, which shows what the engine holds while it answers: `(exit code, what it says, its errors)`."""
        def run_arm(spec, out_dir, rules, config, root="/", note=print, on_start=None, session=None, memory=True, measured=None):
            self.assertEqual((memory, root, list(measured)), (False, self.root, ["llama-vulkan"]))
            on_start(ENGINE, 1)

            def answering(ask):
                self.write_vram(self.shown)
                self.write_engine(ENGINE, self.away)
                session(ask)
                self.write_vram(self.others)

            return self.runner(spec, out_dir, answering, measured)

        with mock.patch.object(arms, "run_arm", run_arm):
            return self.cli("memfit", *argv, "--root", self.root)

    def write_engine(self, pid: int, away: int) -> None:
        """The driver's records of the engine `pid`: two descriptors of one client on the card, `away` bytes of whose buffers are in the PC's memory, and one on the other GPU, which is nobody's business."""
        for fd, pci, client, elsewhere in ((5, CARD_PCI, "77", away), (6, CARD_PCI, "77", away), (7, IGPU_PCI, "78", 3 * GIB)):
            self.write_engine_memory(pid, GIB // 1024, (GIB + elsewhere) // 1024, pci, client, fd)

    def hybrid(self, name: str = "Hybrid-Q4_K_M.gguf", experts: str | None = None, **metadata) -> str:
        """A model of an architecture that the matrix has no terms for, dense (6.9 GiB) unless it has `experts`."""
        return self.add(fixtures.hybrid_gguf(self.work, name, experts, **metadata))


class MeasureTest(MeasureBase):
    def test_a_formula_that_counts_too_much_gives_way_to_the_measured_cost(self):
        # 41 layers of one K/V head of 84 values, K and V, in F16, and the mask of a micro-batch of 512
        model = self.add(fixtures.dense_gguf(self.work, "new.gguf", layers=41, **{
            "general.architecture": "newarch", "newarch.block_count": 41, "newarch.embedding_length": 5120, "newarch.attention.head_count_kv": 1, "newarch.attention.key_length": 84,
            "newarch.context_length": CONTEXT}))
        self.cfg["cost"] = {"context_cap_tokens": CONTEXT}
        before = self.row(model)
        self.assertEqual((before["engine_vram"]["context_bytes_per_token"], before["engine_vram"]["from"]), (14800.0, "formula"))
        self.assertLess(before["config"]["max_context"], CONTEXT)
        document = self.measure(model)
        self.assertEqual(self.contexts(document), [65536, 131072, CONTEXT])
        figures, held = document["figures"], self.weights(model) + self.beside + 4000 * CONTEXT
        self.assertEqual((figures["context_bytes_per_token"], figures["beside_weights_bytes"], figures["holds"]), (4000.0, self.beside, {"context": CONTEXT, "vram_bytes": held}))
        self.assertEqual((figures["kv_bytes"], figures["ubatch"], figures["draft_ubatch"], figures["drafter"]), (2.0, 512, None, None))
        self.assertEqual((figures["of"], figures["build"]), (model, "sha-of-the-build"))
        self.assertEqual(self.registry().measured(model), {"llama-vulkan": figures})
        self.assertEqual((document["loads"], document["why"]), (True, None))
        # the launcher's own row, on a card that has what the longest start held and 256 MiB: the figures say no byte more
        for what, per, beside in (("a whole number of bytes a token", 4000, 512 * MIB), ("a fraction of a byte", 4768.04, 512 * MIB), ("less than nothing beside the weights at a context of 0", 4000, -200 * MIB)):
            with self.subTest(what):
                self.per, self.beside = per, beside
                figures = self.measure(model)["figures"]
                self.assertAlmostEqual(figures["context_bytes_per_token"], per if beside > 0 else 3800, places=3)
                self.assertEqual(figures["beside_weights_bytes"] == 0, beside < 0)
                for asked in (None, CONTEXT):
                    row = self.row_on_a_full_card(model, asked)
                    self.assertEqual((row["config"]["max_context"], row["engine_vram"]["from"], self.warned(row)), (CONTEXT, "measured", []))
                    self.assertIn(figures["holds"]["vram_bytes"] - row["engine_vram"]["vram_bytes"], (0, 1))

    def test_a_header_that_sizes_nothing_gets_the_longest_context_that_holds(self):
        model = self.hybrid()
        self.per, self.beside = 12000, 6 * GIB
        self.assertEqual((self.row(model, CONTEXT)["config"]["max_context"], self.row(model, CONTEXT)["engine_vram"]), (CONTEXT, None))  # taken as asked: nothing sizes it
        document = self.measure(model)
        longest = (self.CARD - self.OTHERS - self.LEFT - self.weights(model) - self.beside) // 12000 // 1024 * 1024
        self.assertTrue(HALF < longest < CONTEXT)
        self.assertEqual(self.contexts(document), [65536, 131072, longest])  # and not at 524,288, the shorter of the two that are wanted
        self.assertEqual(document["figures"]["holds"], {"context": longest, "vram_bytes": self.weights(model) + self.beside + 12000 * longest})
        for asked, served, warned in ((CONTEXT, longest, ["context_limited"]), (longest, longest, [])):
            row = self.row(model, asked)
            self.assertEqual((row["config"]["max_context"], self.warned(row)), (served, warned))

    def test_a_start_reads_a_prompt_that_its_context_holds_and_answers(self):
        self.measure(self.hybrid())
        self.assertEqual(self.asked, [(memfit.PROMPT_BYTES, 32)] * 3)
        with open(os.path.join(workloads.PROMPT_DIR, "long64k.txt"), "rb") as stream:
            text = stream.read()
        self.assertEqual(memfit.PROMPT_BYTES, 54000)
        for context, size in ((65536, 54000), (55024, 54000), (32768, 31744), (4096, 3072)):  # a token is at least a byte, and 1,024 are left for the answer
            prompt = memfit._prompt(context).encode()
            self.assertTrue(text.startswith(prompt))
            self.assertLess(size - len(prompt), 4, context)  # a character of several bytes is not cut in two
            self.assertLessEqual(len(prompt), size)

    def test_an_engine_that_does_not_load_the_file_is_named_and_measures_nothing(self):
        model = self.hybrid()
        self.ends[65536] = (EXITED, NOT_LOADED, False)
        code, out, err = self.command(model, "--engine", "llama-vulkan")
        self.assertEqual((code, err, self.starts), (5, "", [(65536, 0)]))
        document = read_json(re.search(r"^file: (.*)$", out, re.MULTILINE).group(1))
        self.assertEqual((document["loads"], document["figures"]), (False, None))
        self.assertEqual(document["why"], "engine exited with code 1 before it was ready: llama_model_load: error loading model: done_getting_tensors: wrong number of tensors; expected 371, got 365")
        self.assertEqual(document["starts"], [{"context": 65536, "arm": "s1-65536", "ready": False, "held_bytes": None, "weights_bytes": self.weights(model), "spilled": False, "why": document["why"]}])
        self.assertIn(document["why"], out)
        self.assertEqual(self.registry().measured(model), {})
        # a log that does not say why with one of llama.cpp's own words is quoted by its last line
        self.ends[65536] = ("engine exited on signal 11 before it was ready", ["0.01.000.000 I load_tensors: offloading 52 layers to GPU", ""], False)
        document = self.measure(model)
        self.assertEqual((document["loads"], document["why"]), (False, "engine exited on signal 11 before it was ready: load_tensors: offloading 52 layers to GPU"))

    def test_an_exit_for_lack_of_memory_is_tried_at_half_the_context(self):
        model = self.hybrid()
        self.ends[131072] = (EXITED, NO_ROOM, False)
        document = self.measure(model)
        self.assertEqual(self.contexts(document), [65536, 131072, 32768, CONTEXT])  # 65,536 is the longer of the new pair, and has held
        self.assertEqual((document["figures"]["context_bytes_per_token"], document["figures"]["beside_weights_bytes"]), (4000.0, self.beside))
        self.assertEqual(document["starts"][1]["why"], EXITED + ": ggml_backend_vk_buffer_type_alloc_buffer: failed to allocate Vulkan0 buffer of size 17179869184")
        # a card that is full without a word is the same: the log says what went to the PC's memory
        self.ends = {131072: (None, [FULL_CARD], True)}
        document = self.measure(model)
        self.assertEqual(self.contexts(document), [65536, 131072, 32768, CONTEXT])
        self.assertEqual([start["spilled"] for start in document["starts"]], [False, True, False, False])

    def test_a_model_that_does_not_hold_the_shortest_context_is_not_measured(self):
        model = self.hybrid()
        self.ends = dict.fromkeys((65536, 32768, 16384), (EXITED, NO_ROOM, False))
        document = self.measure(model)
        self.assertEqual((self.contexts(document), document["why"]), ([65536, 32768, 16384], "does not hold 16384 tokens"))
        self.assertEqual((document["loads"], document["figures"], self.registry().measured(model)), (True, None, {}))
        self.starts.clear()
        del self.ends[16384]
        self.assertEqual((self.measure(model)["why"], len(self.starts)), ("does not hold 32768 tokens", 3))  # one context alone gives no cost of a token

    def test_a_model_trained_for_a_short_context_that_the_card_does_not_hold_is_not_measured(self):
        """The matrix never limits a context under 4,096 tokens: the search for a row with more room has to end by itself there."""
        for trained, asked in ((4096, 2048), (8192, 4096)):
            with self.subTest(trained=trained):
                model = self.add(fixtures.dense_gguf(self.work, "short-%d.gguf" % trained, layers=95, **{"llama.context_length": trained}))
                self.beside = self.CARD - self.OTHERS - self.weights(model) - 100 * MIB  # the first start leaves under 256 MiB of the card
                self.starts.clear()
                document = self.measure(model)
                self.assertEqual((self.contexts(document), document["why"]), ([asked], "does not hold %d tokens" % asked))
                self.assertEqual((document["figures"], self.registry().measured(model)), (None, {}))

    def test_a_third_start_that_spills_is_made_again_at_a_shorter_context(self):
        model = self.hybrid()
        self.ends[CONTEXT] = (None, [FULL_CARD], True)
        document = self.measure(model)
        self.assertEqual(self.contexts(document), [65536, 131072, CONTEXT, 983040])
        self.assertEqual((document["figures"]["holds"]["context"], document["figures"]["context_bytes_per_token"]), (983040, 4000.0))
        # one that ended for lack of memory, and one that left under 256 MiB of the card, are no better
        self.ends[CONTEXT] = ("engine exited with code 1 during the session", NO_ROOM[:1], True)
        self.assertEqual(self.contexts(self.measure(model)), [65536, 131072, CONTEXT, 983040])
        del self.ends[CONTEXT]
        self.served = {CONTEXT: (self.CARD - self.OTHERS - self.LEFT - self.weights(model) - self.beside) // 4000 + 1000}  # 4 MB more than there is room for
        document = self.measure(model)
        self.assertEqual((self.contexts(document)[3], document["starts"][2]["spilled"]), (983040, False))
        self.assertRegex(document["starts"][2]["why"], "left 25[0-9] MiB of the card free, and 256 are wanted")

    def test_a_context_that_three_starts_could_not_hold_is_not_planned_for(self):
        model = self.add(fixtures.dense_gguf(self.work, "large.gguf", layers=95, **{"llama.context_length": CONTEXT}))  # 18.5 GiB: by 4,000 bytes a token 1,048,576 tokens leave a gigabyte
        self.ends = dict.fromkeys((CONTEXT, 983040, 921600), (None, [FULL_CARD], True))
        document = self.measure(model)
        self.assertEqual((self.contexts(document)[2:], document["figures"]["holds"]["context"]), ([CONTEXT, 983040, 921600], 131072))
        self.assertGreater(document["figures"]["context_bytes_per_token"], 4000)  # what the first two starts say, and the third disproved
        self.assertLess(self.row(model, CONTEXT)["config"]["max_context"], 921600)
        row = self.row_on_a_full_card(model, 131072)
        self.assertEqual((row["config"]["max_context"], self.warned(row)), (131072, []))

    def test_layers_in_the_ram_that_three_starts_could_not_do_with_are_not_planned(self):
        """A MoE trained for 131,072 tokens: the first two starts keep more layers of experts in the RAM than their context needs, and the third, at the same context with fewer, finds the card full."""
        model = self.add(fixtures.hybrid_gguf(self.work, "moe.gguf", "F16", **{"nemotron_h_moe.context_length": 131072}))
        real, more = self.runner, iter([0, 0] + [2 * GIB] * 3)

        def runner(*args):
            self.beside = 512 * MIB + next(more)  # what the first two do not show
            return real(*args)

        with mock.patch.object(self, "runner", runner):
            document = self.measure(model, 131072)
        self.assertEqual((self.contexts(document), [start["spilled"] for start in document["starts"]]), ([65536, 131072, 131072, 122880, 114688], [False, False, True, True, True]))
        figures, row = document["figures"], self.row(model, 131072)
        self.assertEqual((figures["context_bytes_per_token"], figures["holds"]["context"]), (4000.0, 131072))
        self.assertGreater(figures["beside_weights_bytes"], 512 * MIB)
        self.assertEqual((row["config"]["max_context"], self.warned(row)), (131072, ["host_weights"]))
        self.assertGreater(row["config"]["cpu_moe_layers"], self.starts[2][1])  # the context stays, and more layers go to the RAM than in the start that found the card full

    def test_the_launcher_keeps_as_many_layers_in_the_ram_as_the_third_start(self):
        """A MoE larger than the card, wanted at a context that is no longer than the second start's: the third start has fewer layers of experts in the RAM than the two before, and holds more of the card."""
        for trained, wanted in ((131072, 131072), (CONTEXT, 65536), (CONTEXT, 100352)):
            with self.subTest(trained=trained, wanted=wanted):
                model = self.hybrid("moe-%d-%d.gguf" % (trained, wanted), "F16", **{"nemotron_h_moe.context_length": trained})
                room = self.CARD - self.OTHERS - 500 * MIB - 4000 * wanted  # it leaves 500 MiB: more than a measured start has to, and less than the two margins do
                self.starts, (layers, self.beside) = [], next((layers, room - self.weights(model, layers)) for layers in range(52) if room - self.weights(model, layers) >= 512 * MIB)
                document = self.measure(model, wanted)
                self.assertEqual((self.contexts(document), self.starts[2]), ([65536, 131072, wanted], (wanted, layers)))
                self.assertLess(layers, self.starts[0][1])
                self.assertEqual(document["figures"]["holds"], {"context": 131072, "vram_bytes": document["starts"][2]["held_bytes"]})
                row = self.row(model, wanted)
                self.assertEqual((row["config"]["max_context"], row["config"]["cpu_moe_layers"], row["engine_vram"]["from"]), (wanted, layers, "measured"))

    def test_a_third_start_that_is_not_on_the_line_is_planned_again_as_it_was(self):
        """The line is exact at the longest start. One between the two may have held a little less than it says there. One at the context of another start, with other layers of experts in the RAM, may have held a little more
        beside its weights: the line goes through it, because it is the start that the launcher makes."""
        for wanted, more, held_less in ((100352, -3 * MIB, 3 * MIB), (65536, 20 * MIB, 0), (131072, 20 * MIB, 0)):
            with self.subTest(wanted=wanted):
                model, real, self.starts = self.hybrid("moe-%d.gguf" % wanted, "F16"), self.runner, []
                room = self.CARD - self.OTHERS - 500 * MIB - 4000 * wanted
                layers, beside = next((layers, room - self.weights(model, layers)) for layers in range(52) if room - self.weights(model, layers) >= 512 * MIB)

                def runner(spec, *args):
                    self.beside = beside + (more if len(self.starts) == 2 else 0)
                    return real(spec, *args)

                with mock.patch.object(self, "runner", runner):
                    document = self.measure(model, wanted)
                figures, third = document["figures"], document["starts"][2]
                self.assertEqual((self.starts[2], figures["holds"]["vram_bytes"] - third["held_bytes"]), ((wanted, layers), held_less))
                row = self.row(model, wanted)
                self.assertEqual((row["config"]["cpu_moe_layers"], row["engine_vram"]["vram_bytes"] - third["held_bytes"]), (layers, held_less))

    def test_the_context_that_the_engine_serves_is_the_one_that_counts(self):
        self.served = {65536: 69632, CONTEXT: CONTEXT + 4096}
        document = self.measure(self.hybrid())
        self.assertEqual(self.contexts(document), [69632, 131072, CONTEXT + 4096])
        figures = document["figures"]
        self.assertEqual((figures["context_bytes_per_token"], figures["beside_weights_bytes"], figures["holds"]["context"]), (4000.0, self.beside, CONTEXT + 4096))

    def test_a_moe_is_measured_with_layers_of_experts_in_the_ram_and_no_cache(self):
        self.cfg["llama"]["llama-next-vulkan"].update(server_bin=self.cfg["llama"]["llama-vulkan"]["server_bin"], defer_to=[], moe_cache=True)
        model = self.hybrid(experts="F16")  # 29 GiB of experts
        self.per, self.beside = 8000, GIB
        self.assertGreater(self.row(model, CONTEXT, "llama-next-vulkan")["config"].get("cpu_moe_layers") or 0, 0)
        document = self.measure(model, engine="llama-next-vulkan")
        layers = [layers for _, layers in self.starts]
        self.assertEqual((len(set(layers)), 0 in layers), (3, False), layers)
        self.assertEqual([start["weights_bytes"] for start in document["starts"]], [self.weights(model, count) for count in layers])
        for start in document["starts"]:
            self.assertEqual(read_json(os.path.join(os.path.dirname(self.file_of(document)), start["arm"], "arm.json"))["options"]["moe_cache_mib"], 0)
        figures = document["figures"]
        self.assertEqual((figures["context_bytes_per_token"], figures["beside_weights_bytes"], figures["holds"]["context"]), (8000.0, GIB, CONTEXT))
        # the launcher's own start has the expert cache, and is sized with the same costs
        row = self.row(model, CONTEXT, "llama-next-vulkan")
        self.assertGreater(row["config"]["moe_cache_mib"], 0)

    def test_a_dense_model_larger_than_the_card_is_not_measured(self):
        model = self.add(fixtures.dense_gguf(self.work, "large.gguf", layers=128))
        with mock.patch.object(series, "hold_gpu", side_effect=AssertionError("the card was asked for")):
            document = self.measure(model)
        self.assertEqual((document["starts"], self.starts, document["figures"], document["loads"]), ([], [], None, True))
        self.assertRegex(document["why"], r"of its 128 layers stay in the RAM")
        self.assertEqual(self.registry().measured(model), {})

    def test_what_others_take_of_the_card_meanwhile_counts_for_the_third_start(self):
        taken = 1300 * MIB  # what the desktop holds after the second start: a card is free up to 1.5 GB
        for layers, per, beside in ((95, 8000, 3 * GIB), (118, 1000, 256 * MIB)):  # beside so much the second model, of 22.65 GiB, does not fit whole
            with self.subTest(layers=layers):
                model, real = self.add(fixtures.dense_gguf(self.work, "model-%d.gguf" % layers, layers=layers, **{"llama.context_length": CONTEXT})), self.runner
                self.starts, self.others, self.per, self.beside = [], self.OTHERS, per, beside
                self.write_vram(self.others)

                def runner(*args):
                    record = real(*args)
                    if len(self.starts) == 2:
                        self.others = taken
                        self.write_vram(taken)
                    return record

                with mock.patch.object(self, "runner", runner), mock.patch.object(memfit, "RELEASE_WAIT_S", 0):
                    document = self.measure(model)
                contexts, whole = [65536, 131072], layers == 95
                if whole:
                    contexts.append((self.CARD - taken - self.LEFT - self.weights(model) - self.beside) // per // 1024 * 1024)
                self.assertEqual((self.contexts(document), {start["weights_bytes"] for start in document["starts"]}), (contexts, {self.weights(model)}))  # a start of a part of the model would prove nothing
                self.assertEqual(any(re.search(r"no longer context is tried: \d+ of its 118 layers stay in the RAM", note) for note in self.notes), not whole)
                figures = document["figures"]
                self.assertEqual((figures["context_bytes_per_token"], figures["beside_weights_bytes"], figures["holds"]["context"]), (per, self.beside, contexts[-1]))

    def test_a_start_that_left_too_little_of_the_card_proves_nothing(self):
        model = self.hybrid("short.gguf", **{"nemotron_h.context_length": 131072})
        self.beside = self.CARD - self.OTHERS - self.weights(model) - 4000 * 131072 - 100 * MIB  # the second start answers, and leaves 100 MiB of the card free
        document, longest = self.measure(model, 131072), (4000 * 131072 - 156 * MIB) // 4000 // 1024 * 1024
        self.assertEqual((self.contexts(document), [start["why"] for start in document["starts"]]), ([65536, 131072, 32768, longest], [None, "left 100 MiB of the card free, and 256 are wanted", None, None]))
        self.assertEqual((document["figures"]["holds"]["context"], self.row(model, 131072)["config"]["max_context"]), (longest, longest))

    def test_a_start_that_ends_for_another_reason_measures_nothing(self):
        for context, failed, lines, ready, line in ((65536, "not ready after 1800 s", [], False, ""), (65536, "memory guard stopped the engine (mem_available) before it was ready", [], False, ""),
                                                    (131072, EXITED, NOT_LOADED, False, ": llama_model_load: error loading model: done_getting_tensors: wrong number of tensors; expected 371, got 365"),
                                                    (65536, "session failed: http 500: {}", [], True, "")):  # the engine's log says why it ended by itself, and nothing of the others
            with self.subTest(failed):
                model = self.hybrid("model-%d.gguf" % len(self.registry().list()))
                self.ends = {context: (failed, lines, ready)}
                document = self.measure(model)
                self.assertEqual((document["loads"], document["figures"], self.registry().measured(model)), (True, None, {}))  # an engine that was ready once loads the file
                self.assertEqual(document["why"], failed + line)

    def test_a_third_start_that_ends_for_another_reason_leaves_the_figures_of_the_first_two(self):
        self.ends[CONTEXT] = ("session failed: http 500: {}", [], True)
        document = self.measure(self.hybrid())
        self.assertEqual((self.contexts(document), document["figures"]["holds"]["context"], document["figures"]["context_bytes_per_token"]), ([65536, 131072, CONTEXT], 131072, 4000.0))

    def test_what_a_start_has_proven_is_not_started_again(self):
        model = self.hybrid()
        self.assertEqual(self.contexts(self.measure(model, 131072)), [65536, 131072])
        self.assertEqual(self.contexts(self.measure(model, 32768)), [65536, 131072])  # the longest that is wanted
        self.assertEqual(self.contexts(self.measure(model, 200000)), [65536, 131072, 200000])
        moe = self.hybrid("moe.gguf", "F16")
        self.assertEqual(self.contexts(self.measure(moe, 65536)), [65536, 131072, 65536])  # with another count of layers in the RAM it is another start
        self.assertNotEqual(self.starts[-1][1], self.starts[-3][1])
        self.assertEqual(self.registry().measured(moe)["llama-vulkan"]["context_bytes_per_token"], 4000.0)

    def test_a_cost_that_is_no_line_from_the_weights(self):
        """The launcher serves what the longest start held, whatever the shape: a cost of nothing a token would leave the context without a size, and what is held beside the weights is never under 0."""
        model = self.hybrid()
        for shape, context, cost, figures in (("the same at every context", CONTEXT, lambda context: 700 * MIB, (1.0, 700 * MIB - CONTEXT)),
                                              ("faster than the context", CONTEXT, lambda context: 200 * MIB if context == 65536 else 4000 * context, (4000.0, 0)),
                                              ("the same, by a cost that a division rounds up", 983040, lambda context: 200 * MIB if context == 65536 else 4096 * context + 8, (4096.0, 0))):
            with self.subTest(shape):
                measured = self.measure_with(model, cost, context)
                self.assertEqual((measured["context_bytes_per_token"], measured["beside_weights_bytes"], measured["holds"]["context"]), (*figures, context))
                row = self.row_on_a_full_card(model, context)
                self.assertEqual((row["config"]["max_context"], self.warned(row)), (context, []))
        self.assertIsNone(self.measure_with(model, lambda context: -GIB, CONTEXT))

    def measure_with(self, model: str, beside, context: int) -> dict | None:
        """The figures of the model, measured for `context`, when a start holds `beside(its context)` bytes beside its weights."""
        real = self.runner

        def runner(spec, *args):
            self.per, self.beside = 0, beside(spec.options["max_context"])
            return real(spec, *args)

        with mock.patch.object(self, "runner", runner):
            return self.measure(model, context)["figures"]

    def test_the_drafter_of_the_start_is_among_what_the_figures_were_measured_with(self):
        model = self.hybrid()
        drafter = {"path": os.path.join(self.work, "drafter.gguf"), "kind": "dflash2", "bytes": GIB, "experts": 0, "block_size": 16, "most_drafts": 15}
        weights = self.weights
        with mock.patch("firemine.engines.llama.LlamaAdapter.draft_model", return_value=(drafter, None)), \
                mock.patch.object(self, "weights", lambda model_id, layers=0: weights(model_id, layers) + GIB):  # its file is on the card with the model's
            figures = self.measure(model)["figures"]
            self.assertEqual((figures["drafter"], figures["draft_ubatch"], figures["beside_weights_bytes"]), ("dflash2", 512, self.beside))
            self.assertEqual(self.row(model, CONTEXT)["engine_vram"]["from"], "measured")
        self.assertIsNone(self.row(model, CONTEXT)["engine_vram"])  # without its drafter it is another start

    def test_what_needs_measuring(self):
        new, known = self.descriptor(self.hybrid()), self.descriptor(self.hybrid("moe.gguf", "Q4_K"))
        self.registry().set_start(known["id"], {"engine": "llama-vulkan", "options": {}, "config_patch": None})
        self.registry().set_measured(new["id"], "llama-hip", {"kv_bytes": 2.0})
        entries = self.registry().list()
        indexed = classify.classify(fixtures.qwen4_gguf(self.work))
        for what, descriptor, engine, needed in (
                ("an engine that is not llama.cpp's", new, "strata", None),
                ("an image or video model", {**new, "media": {"engine": "comfyui"}}, "llama-vulkan", None),
                ("a model with an indexer", indexed, "llama-vulkan", None),
                ("an architecture that starts here by adoption", {**known, "id": "another-file"}, "llama-vulkan", None),
                ("a model that has its figures", new, "llama-hip", None),
                ("a new architecture", new, "llama-vulkan", "no start of nemotron_h was ever measured on llama-vulkan here"),
                ("adopted on another engine", {**known, "id": "another-file"}, "llama-hip", "no start of nemotron_h_moe was ever measured on llama-hip here"),
                ("a file that the registry does not have", {**new, "id": "another-file", "arch": "brand-new"}, "llama-next-vulkan", "no start of brand-new was ever measured on llama-next-vulkan here")):
            with self.subTest(what):
                self.assertEqual(memfit.needed(entries, descriptor, engine), needed)
        self.assertIsNotNone(memfit.needed([{**entry, "descriptor": None, "error": {"message": "gone"}} for entry in entries], known, "llama-vulkan"))  # a file that is no longer there says nothing

    def test_two_written_models_do_not_vouch_for_each_other(self):
        """`fm-composed` is one name for models that differ as two architectures do: what one was measured to hold says nothing of the other's."""
        header = self.descriptor(self.hybrid())

        def written(model_id: str, name: str | None) -> dict:
            return {**header, "id": model_id, "arch": "fm-composed", "metadata": {"general.basename": name} if name else {}}

        def adopted(descriptor: dict) -> list:
            return [{"id": descriptor["id"], "descriptor": descriptor, "options": {"start": {"engine": "llama-fm-vulkan"}}}]

        why = "no start of fm-composed was ever measured on llama-fm-vulkan here"
        for one, other, needed in (("Ergo", "Ergo", None), ("Ergo", "ergo", None), ("Ergo", "Flint", why), (None, None, why), ("Ergo", None, why)):
            with self.subTest(one=one, other=other):
                self.assertEqual(memfit.needed(adopted(written("a", one)), written("b", other), "llama-fm-vulkan"), needed)

    def test_the_card_is_held_once_for_all_the_starts(self):
        model, held, real, runner = self.hybrid(), [], series.hold_gpu, self.runner

        @contextlib.contextmanager
        def hold_gpu(config, reason, note, **more):
            held.append(reason)
            with real(config, reason, note, **more) as rid:
                yield rid
            held.append("given back")

        def seen(*args):
            self.assertEqual(held, ["overgear memfit %s on llama-vulkan" % model])
            return runner(*args)

        with mock.patch.object(series, "hold_gpu", hold_gpu), mock.patch.object(self, "runner", seen):
            self.measure(model)
        self.assertEqual((len(self.starts), len(held), held[-1]), (3, 2, "given back"))
        # a reservation that the launcher dropped ends it before the next start, which would share the card, and nothing is kept
        self.starts.clear()
        self.registry().set_measured(model, "llama-vulkan", None)
        lost = iter([None, launcher.LauncherError(409, "reservation_lost", "it is gone")])
        with mock.patch.object(launcher, "check_held", side_effect=lost), self.assertRaisesRegex(launcher.LauncherError, "it is gone"):
            self.measure(model)
        self.assertEqual((len(self.starts), self.registry().measured(model)), (1, {}))

    def test_the_file_is_written_before_the_launcher_has_the_figures(self):
        """A kill between the two leaves a model that still needs measuring, and never a launcher that counts with figures that no file explains. Both are written while the card is held."""
        model, given_back, real = self.hybrid(), [], series.hold_gpu

        @contextlib.contextmanager
        def hold_gpu(*args, **more):
            with real(*args, **more) as rid:
                yield rid
            given_back.append(True)

        def killed(registry, model_id, engine, figures):
            document = read_json(os.path.join(paths.lab_root(), "memory", "m1", "MEMFIT.json"))
            self.assertEqual((document["figures"], document["why"], given_back), (figures, None, []))
            raise SystemExit(143)

        with mock.patch.object(series, "hold_gpu", hold_gpu), mock.patch.object(Registry, "set_measured", killed), self.assertRaises(SystemExit):
            self.measure(model)
        self.assertEqual((self.registry().measured(model), memfit.needed(self.registry().list(), self.descriptor(model), "llama-vulkan") is None), ({}, False))

    def test_the_card_is_read_once_the_engine_before_has_let_go_of_it(self):
        model, runner, waits = self.hybrid(), self.runner, []

        def slow(*args):
            record = runner(*args)
            self.write_vram(self.OTHERS + 3 * GIB)  # what the kernel has not taken back yet
            return record

        def sleep(seconds):
            waits.append(seconds)
            if len(waits) % 2 == 0:
                self.write_vram(self.OTHERS)

        self.per, self.beside = 12000, 6 * GIB
        with mock.patch.object(self, "runner", slow), mock.patch.object(memfit.time, "sleep", sleep):
            document = self.measure(model)
        self.assertEqual(len(waits), 6)  # twice after each of the three starts
        self.assertGreater(document["figures"]["holds"]["context"], 900000)  # 3 GiB less would have been 268,435 tokens less


class FullCardTest(MeasureBase):
    """A card with no room for all that an engine asks of it, and an engine that says nothing: ggml-vulkan writes its line for a host buffer alone. A start of that kind shows less than it needs, and what a token costs
    would come out too small."""

    def setUp(self):
        super().setUp()
        self.tells = False
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "q4_0"

    def dense(self) -> str:
        """A dense model of the 32B class: 16.4 GiB on the card."""
        return self.add(fixtures.dense_gguf(self.work, "dense32b.gguf", ff=24200))

    def assertPlanFits(self, model: str, context: int) -> None:
        """The launcher's own start of the model leaves of the card what a start that was measured has to."""
        config = self.row(model, context)["config"]
        held = self.weights(model, config["cpu_moe_layers"] or 0) + self.beside + int(self.per * config["max_context"])
        self.assertGreaterEqual((self.CARD - self.OTHERS - held) // MIB, self.LEFT // MIB, config)

    def test_a_dense_model_is_made_again_at_half_the_context(self):
        model = self.dense()
        self.per, self.beside = 73728, 612 * MIB  # the second start needs 2 GiB more than the card has
        document = self.measure(model, 262144)
        longest = (self.CARD - self.OTHERS - self.LEFT - self.weights(model) - self.beside) // 73728 // 1024 * 1024
        self.assertEqual(self.contexts(document), [65536, 131072, 32768, longest])
        self.assertEqual([start["why"] for start in document["starts"]], [None, "left 97 MiB of the card free, and 256 are wanted", None, None])
        figures = document["figures"]
        self.assertEqual((figures["context_bytes_per_token"], figures["beside_weights_bytes"], figures["holds"]["context"]), (73728.0, self.beside, longest))
        self.assertPlanFits(model, 262144)

    def test_a_moe_is_made_again_with_more_layers_of_experts_in_the_ram(self):
        model = self.hybrid("moe.gguf", "F16")
        self.per, self.beside = 53000, 768 * MIB  # over what the first two starts are planned with, and the longest context is there all the same
        document = self.measure(model, 262144)
        self.assertEqual((self.contexts(document), [start["why"] is None for start in document["starts"]]), ([65536, 65536, 131072, 262144], [False, True, True, True]))
        self.assertLess(self.starts[0][1], self.starts[1][1])
        figures = document["figures"]
        self.assertEqual((figures["context_bytes_per_token"], figures["beside_weights_bytes"], figures["holds"]["context"]), (53000.0, self.beside, 262144))
        self.assertPlanFits(model, 262144)

    def test_a_moe_with_every_expert_in_the_ram_goes_to_half_the_context(self):
        model = self.hybrid("moe.gguf", "Q4_K")  # 7.8 GiB of experts beside 1.4
        self.per, self.beside = 200000, 512 * MIB  # 131,072 tokens are more than the whole card
        document = self.measure(model)
        contexts, least = self.contexts(document), self.weights(model, len(self.descriptor(model)["bytes"]["experts_by_layer"]))
        self.assertEqual((contexts[0], set(contexts[1:-2]), contexts[-2]), (65536, {131072}, 32768))  # the first start held, and is not made again
        self.assertEqual(sorted(self.starts[1:-2]), self.starts[1:-2])
        self.assertEqual((document["starts"][-3]["weights_bytes"], len({start["weights_bytes"] for start in document["starts"][1:-2]})), (least, len(contexts) - 3))  # each with more in the RAM, the last with all
        figures = document["figures"]
        self.assertEqual((figures["context_bytes_per_token"], figures["beside_weights_bytes"], figures["holds"]["context"]), (200000.0, self.beside, contexts[-1]))
        self.assertPlanFits(model, CONTEXT)
        # half the context of a start that had every expert in the RAM is started with all of them there too: it needs most of the card
        model, self.per, self.starts = self.hybrid("large.gguf", "F16"), 600000, []
        document = self.measure(model)
        self.assertEqual([context for context in self.contexts(document) if context < 65536][:2], [32768, 16384])  # no start at 32,768 is made twice
        self.assertEqual(document["figures"]["context_bytes_per_token"], 600000.0)

    def test_a_buffer_that_is_in_the_pcs_memory_whole_is_seen(self):
        """It leaves more of the card free than the margin: only the driver knows of it."""
        model, self.buffer, self.per = self.dense(), GIB, 50000
        self.beside = self.CARD - self.OTHERS - self.weights(model) - 50000 * 131072 + 300 * MIB  # 1.8 GiB: the second start needs 300 MiB more than the card has, and leaves 724 free
        code, out, err = self.command(model, "--engine", "llama-vulkan", "--context", "262144")
        self.assertEqual((code, err), (0, ""), out)
        document = read_json(re.search(r"^file: (.*)$", out, re.MULTILINE).group(1))
        longest = (self.CARD - self.OTHERS - self.LEFT - self.weights(model) - self.beside) // 50000 // 1024 * 1024
        self.assertEqual((self.contexts(document), [start["spilled"] for start in document["starts"]]), ([65536, 131072, 32768, longest], [False, True, False, False]))
        self.assertEqual(document["starts"][1]["why"], "the card was full, and a part went to the PC's memory")
        self.assertEqual((document["figures"]["context_bytes_per_token"], document["figures"]["beside_weights_bytes"]), (50000.0, self.beside))

    def test_a_little_that_is_elsewhere_is_no_spill(self):
        for away, code in ((hardware.ELSEWHERE_BYTES, 0), (hardware.ELSEWHERE_BYTES + 1, 5)):
            with self.subTest(away=away), mock.patch.object(gate, "engine_memory", return_value={"short": away}):
                self.assertEqual(self.command(self.hybrid("model-%d.gguf" % away), "--engine", "llama-vulkan")[0], code)

    def test_what_the_card_holds_after_the_answer_counts(self):
        """A short start can end between two samples of the arm's guard, which then has seen none of what the engine took for the prompt."""
        model, real = self.hybrid(), self.runner

        def runner(*args):
            return {**real(*args), "vram_peak": None}

        with mock.patch.object(self, "runner", runner):
            code, out, err = self.command(model, "--engine", "llama-vulkan")
        self.assertEqual((code, err), (0, ""), out)
        self.assertEqual(self.registry().measured(model)["llama-vulkan"]["holds"]["vram_bytes"], self.weights(model) + self.beside + 4000 * CONTEXT)


class BusyCardTest(MeasureBase):
    """Another program has the card when the measure begins, or takes it between two starts: nothing is said of the model on what that one leaves."""

    def lets_go(self):
        """The other program ends while it is waited for."""
        return mock.patch.object(arms.time, "sleep", lambda seconds: self.write_vram(self.OTHERS))

    def test_a_card_that_is_let_go_of_is_judged_when_it_is_free(self):
        real = memfit.phases._planning_machine
        for what, judged in (("another program alone", None), ("beside the launcher's own engine", True)):  # with that engine stopped the card is still in use
            with self.subTest(what):
                model = self.hybrid("model-%s.gguf" % judged)
                self.write_vram(22 * GIB)
                with self.lets_go(), mock.patch.object(memfit.phases, "_planning_machine", lambda *args: (real(*args)[0], judged or real(*args)[1])):
                    document = self.measure(model)
                self.assertEqual((self.contexts(document), document["why"], document["figures"]["context_bytes_per_token"]), ([65536, 131072, CONTEXT], None, 4000.0))
                self.assertIn("waiting for the card to be free: 23.62 GB of VRAM in use", self.notes)

    def test_a_dense_model_larger_than_the_card_is_judged_when_the_card_is_free(self):
        model, real = self.add(fixtures.dense_gguf(self.work, "large.gguf", layers=128)), memfit.phases._planning_machine
        why = self.measure(model)["why"]

        def unreadable(*args):
            reading, judged = real(*args)
            return {**reading, "gpus": [{**gpu, "vram_used_mib": None} for gpu in reading["gpus"]]}, judged

        for what, planning in (("another program has it", real), ("nothing says what the launcher's own engine holds of it", unreadable)):
            with self.subTest(what):
                self.write_vram(22 * GIB)
                with self.lets_go(), mock.patch.object(memfit.phases, "_planning_machine", planning):
                    document = self.measure(model)
                self.assertEqual((document["why"], document["starts"], document["figures"], document["loads"]), (why, [], None, True))

    def test_a_card_that_stays_in_use_is_an_error(self):
        model = self.hybrid()
        self.write_vram(22 * GIB)
        code, out, err = self.command(model, "--engine", "llama-vulkan")
        self.assertEqual((code, self.starts, self.registry().measured(model)), (1, [], {}), out)
        self.assertRegex(err, r"^overgear: card not free after 0\.3 s: 23\.62 GB of VRAM in use\.")
        self.assertFalse(os.path.exists(os.path.join(paths.lab_root(), "memory", "m1", "MEMFIT.json")))

    def test_a_start_waits_for_the_card_before_it_is_planned(self):
        for after in (1, 2):  # a game that begins when so many starts are made
            with self.subTest(after=after):
                model, real, self.starts = self.hybrid("model-%d.gguf" % after), self.runner, []

                def runner(*args):
                    record = real(*args)
                    if len(self.starts) == after:
                        self.write_vram(18 * GIB)
                    return record

                with mock.patch.object(self, "runner", runner), mock.patch.object(memfit, "RELEASE_WAIT_S", 0), self.lets_go():
                    document = self.measure(model)
                self.assertEqual((self.contexts(document), document["figures"]["holds"]["context"]), ([65536, 131072, CONTEXT], CONTEXT))

    def test_a_card_that_another_program_fills_while_a_start_is_planned_is_an_error(self):
        model, real = self.add(fixtures.dense_gguf(self.work, "large.gguf")), self.runner
        for number, name in ((1, "s1-65536"), (3, "s3-262144")):  # of the third one too: without it the launcher would have the proof of a short context alone, and nothing would say why
            with self.subTest(name):
                self.starts = []

                def runner(*args):
                    if len(self.starts) == number - 1:
                        self.write_vram(12 * GIB)  # a game that starts after the card was found free
                    return real(*args)

                with mock.patch.object(self, "runner", runner), mock.patch.object(memfit, "RELEASE_WAIT_S", 0), \
                        self.assertRaisesRegex(memfit.MemfitError, "another program took a part of the card while %s was planned" % name):
                    self.measure(model)
                self.assertEqual((len(self.starts), self.registry().measured(model)), (number, {}))
                self.write_vram(self.OTHERS)


class CommandTest(MeasureBase):
    def test_it_is_a_command(self):
        self.assertIn("memfit", cli.MODULES)
        cli.build_parser()
        self.assertIn("memfit", cli.COMMANDS)

    def test_a_model_of_the_registry_is_measured_at_the_contexts_that_are_wanted(self):
        model = self.hybrid()
        code, out, err = self.command(model, "--engine", "llama-vulkan")
        self.assertEqual((code, err), (0, ""))
        document = read_json(re.search(r"^file: (.*)$", out, re.MULTILINE).group(1))
        self.assertEqual((document["contexts"], document["engine"], document["model"], document["id"], document["schema"]), ([CONTEXT, HALF], "llama-vulkan", model, "m1", 1))
        for said in ("4,000.0 bytes a token of context", "512 MiB beside the weights", "1048576 tokens held", "K/V of 2.0 bytes a value, -ub 512, no drafter"):
            self.assertIn(said, out)
        code, out, _ = self.command(model, "--engine", "llama-vulkan", "--context", "200000", "--context", "300000")
        document = read_json(re.search(r"^file: (.*)$", out, re.MULTILINE).group(1))
        self.assertEqual((code, document["id"], document["contexts"], self.contexts(document)), (0, "m2", [300000, 200000], [65536, 131072, 300000]))

    def test_a_file_that_is_not_registered_is_registered(self):
        path = fixtures.hybrid_gguf(self.work, "unknown.gguf", None)
        known = len(self.registry().list())
        for _ in range(2):
            code, _, err = self.command(path, "--engine", "llama-vulkan", "--context", "131072")
            self.assertEqual((code, err), (0, ""))
            entries = self.registry().list()
            self.assertEqual((len(entries), entries[-1]["path"], list(entries[-1]["measured_memory"])), (known + 1, path, ["llama-vulkan"]))

    def test_a_context_is_at_most_the_trained_one(self):
        model = self.add(fixtures.hybrid_gguf(self.work, "short.gguf", None, **{"nemotron_h.context_length": 40960}))
        document = self.measure(model, CONTEXT)
        self.assertEqual((document["contexts"], self.contexts(document)), ([40960], [20480, 40960]))
        unknown = self.add(fixtures.hybrid_gguf(self.work, "unsaid.gguf", None, **{"nemotron_h.context_length": None}))
        self.assertEqual(self.contexts(self.measure(unknown, HALF)), [65536, 131072, HALF])

    def refused(self, said: str, *argv: str) -> None:
        """The command refuses with one line, code 1, and has started, held, registered and written nothing."""
        known = self.registry().list()
        with mock.patch.object(series, "hold_gpu", side_effect=AssertionError("the card was asked for")):
            code, out, err = self.command(*argv)
        self.assertEqual((code, out, self.starts, self.registry().list()), (1, "", [], known))
        self.assertRegex(err, "^overgear: .*%s.*\n$" % said)
        self.assertFalse(os.path.exists(os.path.join(paths.lab_root(), "memory")))

    def test_what_it_refuses(self):
        model = self.hybrid()
        other = os.path.join(self.work, "notes.gguf")
        with open(other, "w", encoding="utf-8") as stream:
            stream.write("no model")
        new = fixtures.hybrid_gguf(self.work, "new.gguf", None)  # a file that the registry does not have
        self.refused("strata .*is no engine of llama.cpp", model, "--engine", "strata")
        self.refused("strata .*is no engine of llama.cpp", new, "--engine", "strata")
        self.refused("at least 4096 tokens", new, "--engine", "llama-vulkan", "--context", "512")
        self.refused("llama-hip .*not built", model, "--engine", "llama-hip")
        self.refused("none.gguf", os.path.join(self.work, "none.gguf"), "--engine", "llama-vulkan")
        self.refused("notes.gguf", other, "--engine", "llama-vulkan")
        self.refused("no registered model 'nobody'", "nobody", "--engine", "llama-vulkan")
        self.refused("its formula was measured", self.add(fixtures.qwen4_gguf(self.work)), "--engine", "llama-vulkan")
        self.refused("trained for 2048 tokens", self.add(fixtures.hybrid_gguf(self.work, "tiny.gguf", None, **{"nemotron_h.context_length": 2048})), "--engine", "llama-vulkan")
        self.refused("at least 4096 tokens", model, "--engine", "llama-vulkan", "--context", "512")
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": model}):
            self.refused("drives", model, "--engine", "llama-vulkan")
        gone = self.hybrid("gone.gguf")
        os.remove(self.registry().get(gone)["path"])
        self.refused("no usable registered model '%s': .*gone.gguf" % gone, gone, "--engine", "llama-vulkan")
        with self.assertRaisesRegex(memfit.MemfitError, "no usable registered model 'nobody': no model has this id"):
            memfit.measure("nobody", "llama-vulkan", [CONTEXT], self.cfg, root=self.root, runner=self.runner)
        os.remove(os.path.join(self.root, "sys/class/drm/card1/device/mem_info_vram_used"))
        self.refused("card", model, "--engine", "llama-vulkan")

    def test_the_executor_does_not_measure(self):
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            self.refused("the executor of `exec` may not run it", self.hybrid(), "--engine", "llama-vulkan")

    def test_the_starts_are_arms_of_the_real_runner(self):
        """Four starts of the fake engine through `arms.run_arm`: the card of the fake machine fills when an engine starts and empties when it ends. The layers of experts that a start keeps in the RAM are those of the
        figures that it is given; the second one has a buffer in the PC's memory by the driver's word, and is made again with more of them there."""
        models = os.path.join(self.work, "models")  # not beside the fake llama-server, whose whole folder is its identity: the file is 31 GB of nothing, and is not read
        os.makedirs(models)
        model, real, held, in_ram = self.add(fixtures.hybrid_gguf(models, experts="F16")), arms.run_arm, [], []

        def run_arm(spec, *args, on_start, **more):
            app, reading = arms.arm_app(self.cfg, spec, os.path.join(self.work, "state")), hardware.probe(self.root, rocm_path=self.cfg["rocm_path"])
            in_ram.append(arms._choose(app, spec, reading, False, more["measured"])[2]["cpu_moe_layers"])

            def started(pgid, ticks):
                on_start(pgid, ticks)
                held.append(self.weights(model, in_ram[-1]) + self.beside + 4000 * spec.options["max_context"])
                away = GIB if len(held) == 2 else 0
                self.write_vram(self.OTHERS + held[-1] - away)
                self.write_engine(pgid, away)

            try:
                record = real(spec, *args, on_start=started, **more)
            finally:
                self.write_vram(self.OTHERS)
            self.assertEqual(record["options"]["cpu_moe_layers"], in_ram[-1])
            return record

        with mock.patch.object(arms, "run_arm", run_arm), mock.patch.object(arms.gate, "warm_model_cache", return_value=1.0):
            code, out, err = self.cli("memfit", model, "--engine", "llama-vulkan", "--root", self.root)
        self.assertEqual((code, err), (0, ""), out)
        self.assertEqual((len(held), in_ram[0] < in_ram[1] < in_ram[2]), (4, True), in_ram)  # with no figures they would be as many at every context, which the header does not size
        figures = self.registry().measured(model)["llama-vulkan"]
        self.assertEqual((figures["context_bytes_per_token"], figures["beside_weights_bytes"], figures["holds"]), (4000.0, self.beside, {"context": CONTEXT, "vram_bytes": held[-1]}))
        directory = os.path.join(paths.lab_root(), "memory", "m1")
        self.assertEqual([start["spilled"] for start in read_json(os.path.join(directory, "MEMFIT.json"))["starts"]], [False, True, False, False])
        record = read_json(os.path.join(directory, "s4-1048576", "arm.json"))
        self.assertEqual((record["options"]["max_context"], record["requests"], record["failed"], record["binary_sha256"]), (CONTEXT, [], None, figures["build"]))

    def test_the_reference_has_every_key_of_the_file(self):
        document = self.measure(self.hybrid())
        told = section("REFERENCE.md", "MEMFIT.json")
        for key in {*document, *document["starts"][0], *document["figures"], *document["figures"]["holds"]}:
            self.assertIn("`%s`" % key, told)


if __name__ == "__main__":
    unittest.main()
