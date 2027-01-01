"""Tests of `cpukernels`: which experts a start keeps in the RAM, what `vecdot` prints, and that a measure is made once for a build, its threads and its types. The program is a stand-in: nothing is measured here."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from overgear import cpukernels, machine, series
from tests.launcher import fixtures

PRINTED = """vecdot read threads 12: median 75.0 GB/s best 75.1
vecdot IQ3_S columns 4096 threads 12: median 56.1 GB/s best 56.4
vecdot Q8_0 columns 4096 threads 12: median 75.5 GB/s best 76.0
vecdot IQ9 none (no type of this build has that name)
"""


class ParseTest(unittest.TestCase):
    def test_the_rates_and_the_reasons_are_read(self):
        self.assertEqual(cpukernels.parse(PRINTED), {"read": 75.0, "types": {"IQ3_S": 56.1, "Q8_0": 75.5, "IQ9": None}, "why": {"IQ9": "no type of this build has that name"}})

    def test_a_text_without_the_plain_read_is_an_error(self):
        with self.assertRaisesRegex(machine.MachineError, "no plain read: FAILED: mmap of 1500000000 bytes"):
            cpukernels.parse("FAILED: mmap of 1500000000 bytes\n")


class KernelsBase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.bin = os.path.join(self.dir, "build", "bin")
        headers = os.path.join(self.dir, "checkout", "ggml", "include")
        for directory in (self.bin, headers):
            os.makedirs(directory)
        for path in (*(os.path.join(self.bin, name) for name in ("llama-server", *cpukernels.LIBRARIES)), *(os.path.join(headers, name) for name in ("ggml.h", "ggml-cpu.h"))):
            self.write(path, path)
        self.write(os.path.join(self.dir, "build", "CMakeCache.txt"), "X:STRING=1\nCMAKE_HOME_DIRECTORY:INTERNAL=%s\n" % os.path.join(self.dir, "checkout"))
        self.server = os.path.join(self.bin, "llama-server")
        self.model = os.path.join(self.dir, "model.gguf")
        fixtures.write_gguf(self.model, {"general.architecture": "x"}, [
            ("blk.0.ffn_up_exps.weight", (512, 256, 4), "IQ3_S"), ("blk.1.ffn_down_exps.weight", (256, 256, 4), "IQ3_S"), ("blk.1.ffn_up_exps.weight", (512, 256, 4), "Q8_0"),
            ("blk.2.ffn_up_exps.weight", (512, 256, 4), "Q4_0"), ("blk.0.attn_q.weight", (512, 512), "Q8_0")])
        self.ran: list = []
        self.held: list = []

        def checked(argv, what, env=None):
            self.ran.append(argv)
            if argv[0] == "g++":
                self.write(argv[-1], "")
                return ""
            return PRINTED

        @contextlib.contextmanager
        def hold(config, reason, note, **_):
            self.held.append(reason)
            yield None

        for patch in (mock.patch.object(machine, "_checked", checked), mock.patch.object(machine, "_check_free"), mock.patch.object(series, "hold_gpu", hold), mock.patch.object(machine, "read_key", return_value={"kernel": "1"}),
                      mock.patch.object(cpukernels.paths, "lab_root", return_value=os.path.join(self.dir, "lab"))):
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def write(path: str, text: str) -> None:
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(text)

    def facts(self, threads: int = 12, **more) -> dict | None:
        return cpukernels.facts(self.server, cpukernels.kinds(self.model, 2), threads, config={}, note=lambda line: None, **more)


class KindsTest(KernelsBase):
    def test_the_experts_of_the_layers_in_ram_are_told_by_type(self):
        self.assertEqual(list(cpukernels.kinds(self.model, 2)), ["IQ3_S", "Q8_0"])
        self.assertEqual(cpukernels.kinds(self.model, 2)["IQ3_S"]["columns"], 512)  # of the shape that has the most bytes
        self.assertEqual(list(cpukernels.kinds(self.model, 3)), ["IQ3_S", "Q4_0", "Q8_0"])
        self.assertEqual(cpukernels.kinds(self.model, 0), {})


class FactsTest(KernelsBase):
    def test_a_build_is_measured_once_for_its_threads_and_its_types(self):
        self.assertIsNone(self.facts(measure=False))
        found = self.facts()
        self.assertEqual((found["read"], found["types"]["IQ3_S"], found["threads"]), (75.0, 56.1, 12))
        compiler, program = self.ran
        self.assertIn("-I" + os.path.join(self.dir, "checkout", "ggml", "include"), compiler)
        self.assertLess(compiler.index(os.path.join(machine.NATIVE, cpukernels.SOURCE)), compiler.index(os.path.join(self.bin, "libggml-cpu.so")))
        self.assertEqual(program[1:], ["12", "IQ3_S:512", "Q8_0:512"])
        self.assertEqual((self.facts(), self.facts(measure=False), len(self.ran), len(self.held)), (found, found, 2, 1))
        self.facts(threads=16)
        self.write(os.path.join(self.bin, "libggml-cpu.so"), "another build")
        self.facts()
        self.assertEqual((len(self.ran), len(self.held)), (4, 3))  # the program is the same: it is linked to the library that is there

    def test_a_measure_needs_the_configuration_of_the_hold(self):
        with self.assertRaisesRegex(machine.MachineError, "GPU hold"):
            cpukernels.facts(self.server, cpukernels.kinds(self.model, 2), 12, note=lambda line: None)
        self.assertEqual((self.ran, self.held), ([], []))

    def test_a_build_that_does_not_name_its_source_is_an_error(self):
        os.remove(os.path.join(self.dir, "build", "CMakeCache.txt"))
        with self.assertRaisesRegex(machine.MachineError, "CMakeCache.txt"):
            self.facts()
        self.assertEqual(self.held, [])


class OfProfileTest(KernelsBase):
    TABLE = {"section": "llama"}

    def of(self, measure: bool = True, **start) -> dict | None:
        doc = {"llama": {"start": {"program": self.server, "threads": 12, "options": {"cpu_moe_layers": 2}, **start}}}
        return cpukernels.of_profile(doc, self.TABLE, self.model, measure=measure, config={}, note=lambda line: None)

    def test_a_start_with_experts_in_ram_has_its_kernels_with_their_bytes(self):
        found = self.of()
        self.assertEqual((sorted(found["kinds"]), found["types"]["IQ3_S"]), (["IQ3_S", "Q8_0"], 56.1))

    def test_a_start_with_none_there_asks_for_nothing(self):
        self.assertEqual([self.of(options={}), self.of(options={"cpu_moe_layers": 0}), self.of(threads=None), self.of(program=None), self.of(measure=False)], [None] * 5)
        self.assertEqual((self.ran, self.held), ([], []))

    def test_what_cannot_be_measured_is_said_and_stops_nothing(self):
        os.remove(os.path.join(self.bin, "libggml-cpu.so"))
        self.assertIn("libggml-cpu.so", self.of()["error"])


class SourceTest(unittest.TestCase):
    """The program itself, against the headers of the pinned checkout where this machine has them: it compiles, and refuses a type that ggml does not know."""

    CHECKOUT = os.path.expanduser("~/.cache/firemine/llama.cpp-upstream")

    def test_the_program_compiles(self):
        headers = os.path.join(self.CHECKOUT, "ggml", "include")
        if not os.path.isdir(headers) or not shutil.which("g++"):
            self.skipTest("no checkout of llama.cpp here, or no g++")
        done = subprocess.run(["g++", "-std=c++17", "-march=native", "-fsyntax-only", "-Wall", "-Werror", "-I" + headers, os.path.join(machine.NATIVE, cpukernels.SOURCE)], capture_output=True, text=True, timeout=120)
        self.assertEqual((done.returncode, done.stderr), (0, ""))


if __name__ == "__main__":
    unittest.main()
