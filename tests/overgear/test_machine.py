"""Tests of `machine`: what this PC can do.

Nothing here measures anything: the machine is the fake sysfs/procfs tree of test_gate.py with the files that identify a boot configuration added, the four native programs
(`overgear/native`) are replaced by `machine._run`, which a test makes print the lines that the real programs print (the fixtures below say where their figures are from), and the GPU hold is either
declared taken (`held=True`) or replaced by a recorder.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from overgear import cli, machine, powerlog, series

from . import fast
from .test_gate import FakeMachine

# The real machine of 2026-12-19: what its files say.
KERNEL = "7.2.9-2-cachyos"
CPU = "AMD Ryzen 9 9950X 16-Core Processor"
MEM_TOTAL_KB = 62833360
SPD_PART = "CP32G64C40U5W.M8B1"
CPUINFO = ("processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: %s\n"
           "flags\t\t: fpu vme sse sse2 ssse3 fma avx avx2 avx512f avx512dq avx512bw avx512vl avx512_bf16 avx512_vnni avx512_vbmi amx_bf16_not_here\n\n"
           "processor\t: 1\nvendor_id\t: AuthenticAMD\nmodel name\t: %s\nflags\t\t: fpu sse avx\n" % (CPU, CPU))

# What membw prints at 12 threads on the real machine (the padding is the program's own), and the lines of 8 and 16, which are made up around it.
MEMBW_12 = "threads 12 tile thp prefetch    0: median 74.4 GB/s best 74.9"
MEMBW = "\n".join(["threads  8 tile thp prefetch    0: median 70.1 GB/s best 70.6", MEMBW_12, "threads 16 tile thp prefetch    0: median 73.0 GB/s best 73.8"]) + "\n"
# What vram prints: the card's read speed is what the same reads gave on 2026-10-29 (a study's program, before the card's clock was limited to 2,500 MHz), the link's is the median of the three machine files of December.
VRAM = ("vram_read: median 916.4 GB/s best 917.3 (2048 MiB from hipMalloc, 16 bytes a read, 8 launches a pass)\n"
        "pcie_h2d: median 28.7 GB/s best 28.7 (1024 MiB from pinned memory)\n")
# What it printed until 2026-12-30, when it read 32-bit words: the figure of the machine file of 2026-12-20.
VRAM_OF_32_BITS = VRAM.replace("916.4", "811.0").replace(", 16 bytes a read", "")
# What matrix and gap print, in the words of the programs' source (SourcesTest looks for them there). MADE UP: no card has run them. The hand-made products of 2026-12-19 gave 76 TFLOP/s
# through a library and 2 to 3 us between kernels.
MATRIX = ("matrix_check: 256 outputs, largest difference 3.10e-07 of the sum of the products' sizes\n"
          "matrix_tflops: median 52.3 TFLOP/s best 53.0 (bf16 4096x4096x3072, 7 passes of 10 products)\n")
MATRIX_NONE = "matrix_tflops: none (gfx1036 has no wmma_f32_16x16x16_bf16: a gfx11 card is needed)\n"
GAP = "launch_gap: median 2.41 us best 2.33 (2000 dependent kernels of one stream, 5 passes, the kernels' own clock)\n"


def spd5118(part: str = SPD_PART) -> bytes:
    """A DDR5 SPD of 1024 bytes: the memory type at byte 2 and the module part number at bytes 521 to 550."""
    data = bytearray(1024)
    data[2] = 0x12
    data[521:551] = part.ljust(30).encode("ascii")
    return bytes(data)


def spd_ddr4(part: str) -> bytes:
    """A DDR4 SPD of 512 bytes: the memory type 0x0c and the part number at bytes 329 to 348."""
    data = bytearray(512)
    data[2] = 0x0C
    data[329:349] = part.ljust(20).encode("ascii")
    return bytes(data)


class MachineBase(FakeMachine):
    """The fake root of a PC with its boot configuration, a lab directory, and the programs that `machine` would build and run replaced."""

    def setUp(self):
        super().setUp()
        self.put("proc/sys/kernel/osrelease", KERNEL + "\n")
        self.put("sys/class/dmi/id/bios_version", "0703\n")
        self.put("sys/class/dmi/id/bios_date", "03/10/2026\n")
        self.put("proc/cpuinfo", CPUINFO)
        self.put("proc/meminfo", "MemTotal:       %d kB\nMemFree:        100000 kB\nMemAvailable:   %d kB\nSwapTotal:      0 kB\nSwapFree:       0 kB\n" % (MEM_TOTAL_KB, 40 * 1024 * 1024))
        for address in ("1-0051", "1-0053"):
            self.spd(address)
        self.lab = os.path.join(self.root, "lab")
        self.hipcc = os.path.join(self.root, "opt", "rocm", "bin", "hipcc")
        os.makedirs(os.path.dirname(self.hipcc))
        with open(self.hipcc, "w", encoding="utf-8") as stream:
            stream.write("#!/bin/sh\n")
        for name, value in fast.SERIES.items():
            patch = mock.patch.object(series, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.calls: list = []
        self.outputs = {"membw": (0, MEMBW), "vram": (0, VRAM), "matrix": (0, MATRIX), "gap": (0, GAP), "g++": (0, ""), "hipcc": (0, ""), "rocm_agent_enumerator": (0, "gfx000\ngfx1100\ngfx1036\n")}
        patch = mock.patch.object(machine, "_run", side_effect=self.fake_run)
        patch.start()
        self.addCleanup(patch.stop)
        self.notes: list = []

    def spd(self, address: str, data: bytes | None = None, name: str = "spd5118") -> None:
        directory = os.path.join(self.root, "sys", "bus", "i2c", "devices", address)
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "name"), "w", encoding="utf-8") as stream:
            stream.write(name + "\n")
        with open(os.path.join(directory, "eeprom"), "wb") as stream:
            stream.write(spd5118() if data is None else data)

    def fake_run(self, argv, env=None, timeout=None):
        """What `machine._run` gives: the compilers and the programs by their name, and a record of the call. A compiler leaves an executable file where `-o` says."""
        self.calls.append((list(argv), env))
        name = os.path.basename(argv[0])
        name = next((program for program in ("membw", "vram", "matrix", "gap") if name.startswith(program + "-")), name)
        code, text = self.outputs[name]
        if code == 0 and "-o" in argv:
            target = argv[argv.index("-o") + 1]
            with open(target, "w", encoding="utf-8") as stream:
                stream.write("#!/bin/sh\n")
            os.chmod(target, 0o755)
        return code, text

    def facts(self, **kwargs) -> dict:
        return machine.facts(self.root, lab=self.lab, held=True, note=self.notes.append, config=kwargs.pop("config", {"rocm_path": os.path.join(self.root, "opt", "rocm")}), **kwargs)

    def stored(self) -> list:
        directory = os.path.join(self.lab, "machine")
        return sorted(name for name in os.listdir(directory) if name.endswith(".json")) if os.path.isdir(directory) else []

    def ran(self, name: str) -> list:
        return [call for call in self.calls if os.path.basename(call[0][0]).startswith(name)]


class RegisteredTest(unittest.TestCase):
    def test_the_command_is_registered(self):
        self.assertIn("machine", cli.MODULES)
        cli.build_parser()
        self.assertIn("machine", cli.COMMANDS)


class KeyTest(MachineBase):
    """The key of a boot configuration: what makes the figures of one machine file those of another when it differs."""

    def test_it_holds_the_kernel_the_bios_the_cpu_the_memory_and_its_modules(self):
        self.assertEqual(machine.read_key(self.root), {"kernel": KERNEL, "bios_version": "0703", "bios_date": "03/10/2026", "cpu_model": CPU,
                                                       "mem_total_kib": MEM_TOTAL_KB, "spd_part": [SPD_PART, SPD_PART]})

    def test_the_key_changes_with_the_kernel(self):
        before = machine.key_sha(machine.read_key(self.root))
        self.put("proc/sys/kernel/osrelease", "7.2.10-1-cachyos\n")
        self.assertNotEqual(machine.key_sha(machine.read_key(self.root)), before)

    def test_the_key_changes_with_the_memory_total(self):
        before = machine.key_sha(machine.read_key(self.root))
        self.put("proc/meminfo", "MemTotal:       %d kB\nMemAvailable:   1 kB\n" % (MEM_TOTAL_KB // 2))
        self.assertNotEqual(machine.key_sha(machine.read_key(self.root)), before)

    def test_the_key_changes_with_the_bios_and_with_a_module(self):
        before = machine.key_sha(machine.read_key(self.root))
        self.put("sys/class/dmi/id/bios_version", "0804\n")
        self.assertNotEqual(machine.key_sha(machine.read_key(self.root)), before)
        self.put("sys/class/dmi/id/bios_version", "0703\n")
        self.assertEqual(machine.key_sha(machine.read_key(self.root)), before)
        self.spd("1-0053", spd5118("OTHER.PART"))
        self.assertNotEqual(machine.key_sha(machine.read_key(self.root)), before)

    def test_the_key_does_not_depend_on_what_the_machine_is_doing(self):
        before = machine.key_sha(machine.read_key(self.root))
        self.write_meminfo(avail_kb=1024)
        self.put("proc/meminfo", "MemTotal:       %d kB\nMemAvailable:   1024 kB\n" % MEM_TOTAL_KB)
        self.write_vram(20_000_000_000)
        self.assertEqual(machine.key_sha(machine.read_key(self.root)), before)

    def test_a_ddr4_module_has_its_part_number_at_the_place_of_that_standard(self):
        self.spd("1-0051", spd_ddr4("F4-3600C16D"), name="ee1004")
        os.unlink(os.path.join(self.root, "sys", "bus", "i2c", "devices", "1-0053", "eeprom"))
        os.unlink(os.path.join(self.root, "sys", "bus", "i2c", "devices", "1-0053", "name"))
        self.assertEqual(machine.read_key(self.root)["spd_part"], ["F4-3600C16D"])

    def test_a_device_that_is_not_a_memory_module_is_not_read(self):
        self.spd("1-0050", spd5118("NOT.MEMORY"), name="at24")
        self.assertEqual(machine.read_key(self.root)["spd_part"], [SPD_PART, SPD_PART])

    def test_a_machine_with_no_readable_module_has_none_and_a_key_all_the_same(self):
        shutil.rmtree(os.path.join(self.root, "sys", "bus"))
        self.assertEqual(machine.read_key(self.root)["spd_part"], [])

    def test_a_bios_that_is_not_there_is_none(self):
        shutil.rmtree(os.path.join(self.root, "sys", "class", "dmi"))
        key = machine.read_key(self.root)
        self.assertEqual((key["bios_version"], key["bios_date"]), (None, None))

    def test_a_kernel_that_cannot_be_read_is_an_error_that_names_the_file(self):
        os.unlink(os.path.join(self.root, "proc", "sys", "kernel", "osrelease"))
        with self.assertRaisesRegex(machine.MachineError, "osrelease"):
            machine.read_key(self.root)


class IsaTest(MachineBase):
    def test_the_names_that_matter_are_sorted_and_the_others_left_out(self):
        self.assertEqual(machine.cpu_isa(self.root), ["avx2", "avx512_bf16", "avx512_vnni", "avx512f"])

    def test_only_the_first_processor_is_read(self):
        self.put("proc/cpuinfo", "processor\t: 0\nmodel name\t: X\nflags\t\t: avx2 amx_bf16\n\nprocessor\t: 1\nflags\t\t: avx512f\n")
        self.assertEqual(machine.cpu_isa(self.root), ["amx_bf16", "avx2"])

    def test_a_cpu_with_none_of_them_has_an_empty_list(self):
        self.put("proc/cpuinfo", "processor\t: 0\nmodel name\t: X\nflags\t\t: fpu sse sse2\n")
        self.assertEqual(machine.cpu_isa(self.root), [])


class ParseTest(unittest.TestCase):
    def test_the_line_of_the_real_machine_gives_74_4_for_12_threads(self):
        self.assertEqual(machine.parse_membw(MEMBW_12 + "\n"), {"12": 74.4})

    def test_the_line_with_one_space_between_the_words_is_read_too(self):
        self.assertEqual(machine.parse_membw("threads 12 tile thp prefetch 0: median 74.4 GB/s best 74.9\n"), {"12": 74.4})

    def test_every_thread_count_of_the_output_is_read(self):
        self.assertEqual(machine.parse_membw(MEMBW), {"8": 70.1, "12": 74.4, "16": 73.0})

    def test_lines_that_are_not_figures_are_ignored(self):
        self.assertEqual(machine.parse_membw("starting\n" + MEMBW_12 + "\nbye\n"), {"12": 74.4})

    def test_an_output_with_no_figure_is_an_error_that_quotes_its_last_line(self):
        with self.assertRaisesRegex(machine.MachineError, "FAILED: mmap"):
            machine.parse_membw("hello\nFAILED: mmap of 3008102400 bytes\n")

    def test_the_two_figures_of_the_card_programs_are_read(self):
        self.assertEqual(machine.parse_vram(VRAM), (916.4, 28.7))

    def test_a_card_program_that_printed_one_figure_is_an_error(self):
        with self.assertRaisesRegex(machine.MachineError, "pcie_h2d"):
            machine.parse_vram(VRAM.splitlines()[0] + "\nFAILED hipMemcpy(plain, host, copy_bytes, hipMemcpyHostToDevice): out of memory\n")


    def test_the_matrix_line_gives_the_median_and_no_reason(self):
        self.assertEqual(machine.parse_matrix(MATRIX), (52.3, None))

    def test_a_device_with_no_such_instruction_gives_none_and_the_programs_reason(self):
        self.assertEqual(machine.parse_matrix(MATRIX_NONE), (None, "gfx1036 has no wmma_f32_16x16x16_bf16: a gfx11 card is needed"))

    def test_a_matrix_program_that_printed_no_figure_is_an_error_that_quotes_its_last_line(self):
        with self.assertRaisesRegex(machine.MachineError, "matrix printed no matrix_tflops line: matrix_check: 256 outputs"):
            machine.parse_matrix(MATRIX.splitlines()[0] + "\n")

    def test_the_gap_line_gives_the_median(self):
        self.assertEqual(machine.parse_gap(GAP), 2.41)

    def test_a_gap_program_that_printed_no_figure_is_an_error(self):
        with self.assertRaisesRegex(machine.MachineError, "gap printed no launch_gap line: FAILED hipMalloc"):
            machine.parse_gap("FAILED hipMalloc(&stamps, (size_t)KERNELS * 16): out of memory\n")


class FactsTest(MachineBase):
    def test_a_measurement_gives_the_key_the_isa_and_the_figures_and_is_stored_under_the_key(self):
        found = self.facts()
        self.assertEqual(found["key"], machine.read_key(self.root))
        self.assertEqual(found["cpu_isa"], ["avx2", "avx512_bf16", "avx512_vnni", "avx512f"])
        self.assertEqual(found["ram_read_gbps"], {"8": 70.1, "12": 74.4, "16": 73.0})
        self.assertEqual((found["vram_read_gbps"], found["pcie_h2d_gbps"], found["gpu_note"]), (916.4, 28.7, None))
        self.assertEqual((found["matrix_tflops"], found["matrix_note"], found["launch_gap_us"]), (52.3, None, 2.41))
        self.assertRegex(found["at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")
        self.assertEqual(self.stored(), [machine.key_sha(found["key"]) + ".json"])
        with open(os.path.join(self.lab, "machine", self.stored()[0]), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), found)

    def test_a_stored_file_is_read_and_nothing_is_measured(self):
        first = self.facts()
        self.calls.clear()
        again = self.facts()
        self.assertEqual(again, first)
        self.assertEqual(self.calls, [])

    def test_it_is_read_back_the_same_through_the_file(self):
        first = self.facts()
        self.assertEqual(machine.facts(self.root, measure=False, lab=self.lab, note=self.notes.append), first)

    def test_with_no_measuring_and_no_file_the_figures_are_none_and_nothing_is_run_or_written(self):
        found = machine.facts(self.root, measure=False, lab=self.lab, note=self.notes.append)
        self.assertEqual((found["ram_read_gbps"], found["vram_read_gbps"], found["pcie_h2d_gbps"], found["matrix_tflops"], found["launch_gap_us"], found["at"]), (None,) * 6)
        self.assertEqual(found["key"], machine.read_key(self.root))
        self.assertEqual(self.calls, [])
        self.assertEqual(self.stored(), [])

    def test_again_measures_a_stored_file_anew_and_says_which_it_replaced(self):
        first = self.facts()
        self.outputs["membw"] = (0, MEMBW.replace("74.4", "75.5"))
        again = self.facts(again=True)
        self.assertEqual(again["ram_read_gbps"]["12"], 75.5)
        self.assertEqual(again["replaced"]["file"], os.path.join(self.lab, "machine", machine.key_sha(first["key"]) + ".json"))
        self.assertEqual(again["replaced"]["at"], first["at"])
        self.assertIn("again", again["replaced"]["why"])
        self.assertEqual(self.stored(), [machine.key_sha(first["key"]) + ".json"])

    def test_a_file_of_another_boot_configuration_is_not_used_and_is_named(self):
        old = self.facts()
        old_name = self.stored()[0]
        self.put("proc/sys/kernel/osrelease", "7.2.10-1-cachyos\n")
        self.calls.clear()
        found = self.facts()
        self.assertTrue(self.ran("membw"), "the figures of the other kernel were used")
        self.assertEqual(found["key"]["kernel"], "7.2.10-1-cachyos")
        self.assertEqual(found["replaced"]["file"], os.path.join(self.lab, "machine", old_name))
        self.assertEqual(found["replaced"]["at"], old["at"])
        self.assertIn(KERNEL, found["replaced"]["why"])
        self.assertIn("7.2.10-1-cachyos", found["replaced"]["why"])
        self.assertEqual(len(self.stored()), 2, "the old file stays: it is the record of that boot configuration")
        self.assertTrue(any(old_name in note for note in self.notes), self.notes)

    def test_the_file_of_another_key_is_named_even_when_nothing_is_measured(self):
        self.facts()
        self.put("proc/meminfo", "MemTotal:       %d kB\nMemAvailable:   %d kB\n" % (MEM_TOTAL_KB // 2, 20 * 1024 * 1024))
        found = machine.facts(self.root, measure=False, lab=self.lab, note=self.notes.append)
        self.assertIsNone(found["at"])
        self.assertIn("MemTotal", found["replaced"]["why"])

    def measured_at(self, kernel: str, at: str) -> dict:
        """The facts of a machine of another kernel, said to be measured at `at`."""
        self.put("proc/sys/kernel/osrelease", kernel + "\n")
        with mock.patch.object(machine, "_now", return_value=at):
            return self.facts()

    def test_the_newest_of_several_files_of_other_keys_by_its_time_is_the_one_named(self):
        self.measured_at("7.2.8-1-cachyos", "2026-12-19T10:00:00+01:00")
        self.measured_at("7.2.10-1-cachyos", "2026-12-19T12:00:00+01:00")
        self.measured_at("7.2.9-9-cachyos", "2026-12-19T11:00:00+01:00")  # measured last, and said to be older than the second
        third = self.measured_at("7.2.11-1-cachyos", "2026-12-19T13:00:00+01:00")
        self.assertEqual(third["replaced"]["at"], "2026-12-19T12:00:00+01:00")
        self.assertIn("7.2.10-1-cachyos", third["replaced"]["why"])

    def test_files_that_say_the_same_second_are_told_apart_by_their_last_change(self):
        for number, kernel in enumerate(("7.2.8-1-cachyos", "7.2.10-1-cachyos", "7.2.9-9-cachyos", "7.2.12-1-cachyos")):
            self.measured_at(kernel, "2026-12-19T10:00:00+01:00")
            [path] = [os.path.join(self.lab, "machine", name) for name in self.stored() if machine.key_sha(machine.read_key(self.root)) in name]
            os.utime(path, (1_000_000 + 100 * (3 - number),) * 2)  # the first one written changed last: the order of writing is not the answer
        third = self.measured_at("7.2.11-1-cachyos", "2026-12-19T13:00:00+01:00")
        self.assertIn("7.2.8-1-cachyos", third["replaced"]["why"])

    def test_a_stored_file_that_is_not_a_machine_file_is_an_error_and_again_replaces_it(self):
        key = machine.read_key(self.root)
        os.makedirs(os.path.join(self.lab, "machine"))
        path = os.path.join(self.lab, "machine", machine.key_sha(key) + ".json")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("{not json")
        with self.assertRaisesRegex(machine.MachineError, "is not a machine file"):
            self.facts()
        self.assertEqual(self.calls, [])
        found = self.facts(again=True)
        self.assertEqual(found["ram_read_gbps"]["12"], 74.4)

    def test_the_card_programs_are_left_out_and_say_why_when_hipcc_is_not_there(self):
        os.unlink(self.hipcc)
        found = self.facts()
        self.assertEqual((found["vram_read_gbps"], found["pcie_h2d_gbps"]), (None, None))
        self.assertIn("no hipcc at %s" % self.hipcc, found["gpu_note"])
        self.assertEqual(found["ram_read_gbps"]["12"], 74.4)
        self.assertEqual(self.ran("vram"), [])

    def test_the_card_program_is_built_for_each_gpu_the_machine_names_and_not_for_the_placeholder(self):
        self.facts()
        build = self.ran("hipcc")[0][0]
        self.assertEqual([word for word in build if word.startswith("--offload-arch")], ["--offload-arch=gfx1100", "--offload-arch=gfx1036"])
        self.assertTrue(any(word.endswith("vram.cpp") for word in build), build)

    def test_hipcc_is_told_where_rocm_is_when_the_environment_does_not_say(self):
        """hipcc finds `hip/hip_runtime.h` only with `ROCM_PATH`, and what systemd starts has none."""
        with mock.patch.dict(os.environ):
            os.environ.pop("ROCM_PATH", None)
            self.facts()
        self.assertEqual([env and env.get("ROCM_PATH") for _, env in self.ran("hipcc")], [os.path.join(self.root, "opt", "rocm")] * 3)

    def test_a_machine_that_names_no_gpu_leaves_the_card_programs_out_and_says_so(self):
        self.outputs["rocm_agent_enumerator"] = (0, "gfx000\n")
        found = self.facts()
        self.assertEqual((found["vram_read_gbps"], found["pcie_h2d_gbps"]), (None, None))
        self.assertIn("rocm_agent_enumerator", found["gpu_note"])

    def test_the_matrix_program_is_built_for_the_gfx11_cards_only_and_the_gap_program_for_every_card(self):
        self.facts()
        matrix = self.ran("hipcc")[1][0]
        self.assertEqual([word for word in matrix if word.startswith("--offload-arch")], ["--offload-arch=gfx1100"])
        self.assertTrue(any(word.endswith("matrix.cpp") for word in matrix), matrix)
        gap = self.ran("hipcc")[2][0]
        self.assertEqual([word for word in gap if word.startswith("--offload-arch")], ["--offload-arch=gfx1100", "--offload-arch=gfx1036"])
        self.assertTrue(any(word.endswith("gap.cpp") for word in gap), gap)
        programs = ("membw", "vram", "matrix", "gap")
        self.assertEqual([name for call in self.calls for name in programs if os.path.basename(call[0][0]).startswith(name + "-")], list(programs))

    def test_the_matrix_and_gap_programs_see_the_first_gpu_like_the_card_program(self):
        with mock.patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "1"}):
            self.facts()
        for name in ("matrix", "gap"):
            self.assertEqual(self.ran(name)[0][1]["HIP_VISIBLE_DEVICES"], "1")

    def test_a_machine_with_no_gfx11_card_has_no_matrix_figure_and_says_why_but_measures_the_rest(self):
        self.outputs["rocm_agent_enumerator"] = (0, "gfx000\ngfx1201\n")
        found = self.facts()
        self.assertIsNone(found["matrix_tflops"])
        self.assertIn("gfx1201", found["matrix_note"])
        self.assertIn("gfx11", found["matrix_note"])
        self.assertEqual(self.ran("matrix"), [])
        self.assertEqual((found["vram_read_gbps"], found["launch_gap_us"], found["gpu_note"]), (916.4, 2.41, None))

    def test_a_card_that_the_program_finds_without_the_instruction_gives_none_and_the_programs_reason(self):
        self.outputs["matrix"] = (0, MATRIX_NONE)
        found = self.facts()
        self.assertEqual((found["matrix_tflops"], found["matrix_note"]), (None, "gfx1036 has no wmma_f32_16x16x16_bf16: a gfx11 card is needed"))
        self.assertEqual(found["launch_gap_us"], 2.41)

    def test_the_matrix_and_gap_figures_are_left_out_with_the_other_card_figures_when_hipcc_is_not_there(self):
        os.unlink(self.hipcc)
        found = self.facts()
        self.assertEqual((found["matrix_tflops"], found["launch_gap_us"]), (None, None))
        self.assertIn("no hipcc at %s" % self.hipcc, found["gpu_note"])
        self.assertEqual((self.ran("matrix"), self.ran("gap")), ([], []))

    def test_a_matrix_check_that_fails_gives_no_rate_and_its_reason_and_the_other_figures_stay(self):
        """Review 8, finding 16: a microbenchmark that fails ended the loop, on llama.cpp too, which needs neither figure to decode."""
        self.outputs["matrix"] = (1, "matrix_check: 256 outputs, largest difference 8.00e-01 of the sum of the products' sizes\nFAILED matrix check: the product differs from the one in double precision\n")
        found = self.facts()
        self.assertEqual((found["matrix_tflops"], found["gpu_note"]), (None, None))
        self.assertRegex(found["matrix_note"], r"^matrix failed \(exit code 1\): FAILED matrix check")
        self.assertEqual((found["ram_read_gbps"], found["vram_read_gbps"], found["pcie_h2d_gbps"], found["launch_gap_us"]), ({"8": 70.1, "12": 74.4, "16": 73.0}, 916.4, 28.7, 2.41))
        self.assertEqual(self.stored(), [machine.key_sha(found["key"]) + ".json"])
        self.assertTrue(any("matrix" in note and "not stated" in note for note in self.notes), self.notes)

    def test_a_gap_program_that_fails_gives_no_gap_and_its_reason_and_the_other_figures_stay(self):
        self.outputs["gap"] = (1, "FAILED hipDeviceAttributeWallClockRate: the device does not say the rate of its constant clock\n")
        found = self.facts()
        self.assertIsNone(found["launch_gap_us"])
        self.assertRegex(found["gpu_note"], r"^gap failed \(exit code 1\): FAILED hipDeviceAttributeWallClockRate.*constant clock")
        self.assertEqual((found["matrix_tflops"], found["vram_read_gbps"], found["matrix_note"]), (52.3, 916.4, None))

    def test_a_program_that_prints_no_figure_is_a_failed_program_too(self):
        self.outputs["gap"] = (0, "warming up\n")
        found = self.facts()
        self.assertIsNone(found["launch_gap_us"])
        self.assertIn("gap printed no launch_gap line: warming up", found["gpu_note"])

    def test_two_card_programs_that_fail_say_both_reasons_in_the_note_of_the_card(self):
        self.outputs["vram"] = (1, "FAILED hipMalloc(&plain, read_bytes): out of memory\n")
        self.outputs["gap"] = (1, "FAILED hipDeviceAttributeWallClockRate\n")
        found = self.facts()
        self.assertEqual((found["vram_read_gbps"], found["pcie_h2d_gbps"], found["launch_gap_us"]), (None, None, None))
        self.assertRegex(found["gpu_note"], r"^vram failed .*out of memory; gap failed .*WallClockRate$")
        self.assertEqual(found["matrix_tflops"], 52.3)

    def test_a_compiler_of_the_card_that_fails_for_one_program_leaves_that_one_out_with_its_reason(self):
        real = self.fake_run

        def run(argv, env=None, timeout=None):
            if os.path.basename(argv[0]) == "hipcc" and any(word.endswith("matrix.cpp") for word in argv):
                self.calls.append((list(argv), env))
                return 1, "matrix.cpp:1: error: unknown type name\n"
            return real(argv, env, timeout)

        with mock.patch.object(machine, "_run", side_effect=run):
            found = self.facts()
        self.assertIsNone(found["matrix_tflops"])
        self.assertRegex(found["matrix_note"], r"hipcc on matrix\.cpp failed .*unknown type name")
        self.assertEqual((found["vram_read_gbps"], found["launch_gap_us"]), (916.4, 2.41))

    def test_a_stored_file_without_the_matrix_and_gap_figures_is_measured_again_all_of_it(self):
        first = self.facts()
        path = os.path.join(self.lab, "machine", self.stored()[0])
        old = {name: value for name, value in first.items() if name not in ("matrix_tflops", "matrix_note", "launch_gap_us")}
        old["ram_read_gbps"]["12"] = 99.9  # a figure of the old file that a measurement anew does not keep
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(old, stream)
        self.calls.clear()
        found = self.facts()
        self.assertTrue(self.ran("membw"), "all of it is measured again, the RAM too")
        self.assertEqual((found["ram_read_gbps"]["12"], found["matrix_tflops"], found["launch_gap_us"]), (74.4, 52.3, 2.41))
        self.assertEqual(found["replaced"]["file"], path)
        self.assertEqual(found["replaced"]["at"], first["at"])
        self.assertIn("matrix_tflops, matrix_note, launch_gap_us", found["replaced"]["why"])
        self.assertEqual(self.stored(), [machine.key_sha(first["key"]) + ".json"])
        self.assertEqual(machine.facts(self.root, measure=False, lab=self.lab, note=self.notes.append), found)

    def test_without_measuring_a_stored_file_without_them_says_they_are_missing_and_gives_no_figure(self):
        first = self.facts()
        path = os.path.join(self.lab, "machine", self.stored()[0])
        with open(path, "w", encoding="utf-8") as stream:
            json.dump({name: value for name, value in first.items() if name not in ("matrix_tflops", "matrix_note", "launch_gap_us")}, stream)
        self.calls.clear()
        found = machine.facts(self.root, measure=False, lab=self.lab, note=self.notes.append)
        self.assertEqual(self.calls, [])
        self.assertEqual((found["at"], found["matrix_tflops"], found["launch_gap_us"], found["ram_read_gbps"]), (None,) * 4)
        self.assertEqual(found["replaced"]["file"], path)
        self.assertIn("matrix_tflops", found["replaced"]["why"])
        self.assertIn("launch_gap_us", found["replaced"]["why"])
        with open(path, encoding="utf-8") as stream:
            self.assertNotIn("matrix_tflops", json.load(stream), "the file is not touched: only a measurement writes it")

    def programs(self) -> str:
        """A copy of the directory of the programs, which `machine` reads from now on: a test may change a source there."""
        native = os.path.join(self.root, "native")
        shutil.copytree(machine.NATIVE, native)
        patch = mock.patch.object(machine, "NATIVE", native)
        patch.start()
        self.addCleanup(patch.stop)
        return native

    def test_the_file_says_which_programs_gave_its_figures(self):
        found = self.facts()
        self.assertEqual(sorted(found["program_hashes"]), ["gap.cpp", "matrix.cpp", "membw.cpp", "vram.cpp"])
        with open(os.path.join(machine.NATIVE, "vram.cpp"), "rb") as stream:
            self.assertEqual(found["program_hashes"]["vram.cpp"], hashlib.sha256(stream.read()).hexdigest()[:12])
        self.assertEqual(found["program_hashes"], machine.facts(self.root, measure=False, lab=os.path.join(self.root, "empty"))["program_hashes"])  # of facts that nobody measured too

    def test_the_figures_of_a_program_that_has_changed_are_measured_again(self):
        """The reader of the card's memory was replaced on 2026-12-30, and the file of the same boot configuration held the figure of the old one."""
        native = self.programs()
        with open(os.path.join(native, "vram.cpp"), "a", encoding="utf-8") as stream:
            stream.write("// the reader of before\n")
        self.outputs["vram"] = (0, VRAM_OF_32_BITS)
        before = self.facts()
        self.assertEqual(before["vram_read_gbps"], 811.0)
        shutil.copy(os.path.join(os.path.dirname(machine.__file__), "native", "vram.cpp"), native)
        self.outputs["vram"] = (0, VRAM)
        path = os.path.join(self.lab, "machine", self.stored()[0])
        unmeasured = machine.facts(self.root, measure=False, lab=self.lab, note=self.notes.append)  # whoever only reads gets no figure of the old program
        self.assertEqual((unmeasured["at"], unmeasured["vram_read_gbps"], unmeasured["ram_read_gbps"]), (None,) * 3)
        self.assertEqual((unmeasured["replaced"]["file"], unmeasured["replaced"]["at"]), (path, before["at"]))
        self.assertRegex(unmeasured["replaced"]["why"], r"^vram\.cpp has changed since the file was measured")
        with open(path, encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), before)
        self.calls.clear()
        found = self.facts()
        self.assertEqual((found["vram_read_gbps"], found["replaced"]), (916.4, unmeasured["replaced"]))
        self.assertTrue(self.ran("membw"), "all of it is measured again, the RAM too")
        self.assertEqual(len(self.stored()), 1)
        self.calls.clear()
        self.assertEqual((self.facts(), self.calls), (found, []))

    def test_a_file_of_before_the_hashes_is_measured_again(self):
        first = self.facts()
        path = os.path.join(self.lab, "machine", self.stored()[0])
        with open(path, "w", encoding="utf-8") as stream:
            json.dump({**{name: value for name, value in first.items() if name != "program_hashes"}, "vram_read_gbps": 767.3}, stream)  # the machine file of 2026-12-29
        found = self.facts()
        self.assertEqual(found["vram_read_gbps"], 916.4)
        self.assertIn("the file has no program_hashes", found["replaced"]["why"])

    def test_the_program_that_reads_the_ram_is_built_with_gpp_and_run_for_8_12_and_16_threads(self):
        self.facts()
        build = self.ran("g++")[0][0]
        self.assertIn("-pthread", build)
        self.assertTrue(any(word.endswith("membw.cpp") for word in build), build)
        self.assertEqual(self.ran("membw")[0][0][1:], ["8", "12", "16"])

    def test_the_card_programs_see_the_first_gpu_unless_the_environment_says_another(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
            self.facts()
        self.assertEqual(self.ran("vram")[0][1]["HIP_VISIBLE_DEVICES"], "0")
        with mock.patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "1"}):
            self.facts(again=True)
        self.assertEqual(self.ran("vram")[-1][1]["HIP_VISIBLE_DEVICES"], "1")

    def test_a_ram_program_that_fails_gives_no_bandwidth_and_its_last_line_and_the_card_figures_stay(self):
        self.outputs["membw"] = (1, "starting\nFAILED: mmap of 3008102400 bytes\n")
        found = self.facts()
        self.assertIsNone(found["ram_read_gbps"])
        self.assertRegex(found["ram_note"], r"^membw failed \(exit code 1\): FAILED: mmap of 3008102400 bytes")
        self.assertEqual((found["vram_read_gbps"], found["matrix_tflops"], found["launch_gap_us"]), (916.4, 52.3, 2.41))
        self.assertEqual(self.stored(), [machine.key_sha(found["key"]) + ".json"])
        self.assertIsNone(machine.ram_gbps(found, 12))  # no floor of the RAM is stated, as with any figure that is not there

    def test_a_ram_program_that_prints_too_few_thread_counts_is_a_failed_program(self):
        self.outputs["membw"] = (0, MEMBW.splitlines()[0] + "\n")
        found = self.facts()
        self.assertIsNone(found["ram_read_gbps"])
        self.assertIn("membw printed no figure for", found["ram_note"])

    def test_a_compiler_that_fails_gives_no_bandwidth_and_its_last_line(self):
        self.outputs["g++"] = (1, "membw.cpp:3: error: no such file\nmembw.cpp: 1 error generated\n")
        found = self.facts()
        self.assertIsNone(found["ram_read_gbps"])
        self.assertRegex(found["ram_note"], r"g\+\+ .*1 error generated")

    def test_the_card_program_that_fails_gives_no_figure_and_its_reason(self):
        self.outputs["vram"] = (1, "FAILED hipMalloc(&plain, read_bytes): out of memory\n")
        found = self.facts()
        self.assertEqual((found["vram_read_gbps"], found["pcie_h2d_gbps"]), (None, None))
        self.assertRegex(found["gpu_note"], r"vram .*out of memory")
        self.assertEqual(found["ram_read_gbps"], {"8": 70.1, "12": 74.4, "16": 73.0})

    def test_a_program_is_built_once_for_one_source_and_one_compiler_line(self):
        self.facts()
        self.facts(again=True)
        self.assertEqual((len(self.ran("g++")), len(self.ran("hipcc"))), (1, 3), "the three card programs are built once each, and not again by `again`")

    def test_a_card_that_holds_an_engine_is_refused(self):
        self.write_vram(21_000_000_000)
        with self.assertRaisesRegex(machine.MachineError, "free card.*card not free"):
            self.facts()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.stored(), [])

    def test_the_ram_test_needs_8_gb_available_and_takes_exactly_that(self):
        self.put("proc/meminfo", "MemTotal:       %d kB\nMemAvailable:   %d kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\nMemFree: 1 kB\n" % (MEM_TOTAL_KB, 8 * 1024 * 1024 - 1))
        with self.assertRaisesRegex(machine.MachineError, "at least 8 GiB"):
            self.facts()
        self.assertEqual(self.calls, [])
        self.put("proc/meminfo", "MemTotal:       %d kB\nMemAvailable:   %d kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\nMemFree: 1 kB\n" % (MEM_TOTAL_KB, 8 * 1024 * 1024))
        self.assertEqual(self.facts()["ram_read_gbps"]["12"], 74.4)

    def test_the_gpu_is_held_for_the_measuring_and_not_for_the_reading(self):
        entered = []

        @contextlib.contextmanager
        def hold(config, reason, note, on_busy=None):
            entered.append(reason)
            yield None

        config = {"rocm_path": os.path.join(self.root, "opt", "rocm")}
        with mock.patch.object(series, "hold_gpu", hold):
            found = machine.facts(self.root, lab=self.lab, config=config, note=self.notes.append)
            self.assertEqual(entered, ["overgear machine"])
            self.assertEqual(machine.facts(self.root, lab=self.lab, config=config, note=self.notes.append), found)
            self.assertEqual(entered, ["overgear machine"], "a stored file takes no hold")

    def test_measuring_without_a_hold_and_without_the_configuration_to_take_one_is_an_error(self):
        with self.assertRaisesRegex(machine.MachineError, "inside the GPU hold"):
            machine.facts(self.root, lab=self.lab, note=self.notes.append)
        self.assertEqual(self.calls, [])

    def test_the_bandwidth_asked_for_a_thread_count_is_the_measured_one_or_the_nearest(self):
        found = self.facts()
        self.assertEqual(machine.ram_gbps(found, 12), 74.4)
        self.assertEqual(machine.ram_gbps(found, 14), 74.4, "14 is as near to 12 as to 16: a tie goes to the lower count")
        self.assertEqual(machine.ram_gbps(found, 30), 73.0)
        self.assertEqual(machine.ram_gbps(found, 1), 70.1)
        self.assertIsNone(machine.ram_gbps(machine.facts(self.root, measure=False, lab=os.path.join(self.root, "empty")), 12))


class StaleTest(MachineBase):
    def test_facts_of_this_boot_are_not_stale(self):
        self.assertIsNone(machine.stale(self.facts(), self.root))

    def test_a_kernel_that_changed_is_named_with_the_old_and_the_new(self):
        found = self.facts()
        self.put("proc/sys/kernel/osrelease", "7.2.10-1-cachyos\n")
        why = machine.stale(found, self.root)
        self.assertIn("the kernel was %s and is 7.2.10-1-cachyos" % KERNEL, why)
        self.assertIn(found["at"], why)

    def test_every_difference_is_named(self):
        found = self.facts()
        self.put("sys/class/dmi/id/bios_version", "0804\n")
        self.put("proc/meminfo", "MemTotal:       1000 kB\nMemAvailable:   1 kB\n")
        self.spd("1-0053", spd5118("OTHER.PART"))
        why = machine.stale(found, self.root)
        for words in ("the BIOS version was 0703 and is 0804", "MemTotal was %d KiB and is 1000 KiB" % MEM_TOTAL_KB, "the memory modules were"):
            self.assertIn(words, why)

    def test_facts_with_no_key_are_stale(self):
        self.assertIn("no key", machine.stale({"at": "x"}, self.root))


class SourcesTest(unittest.TestCase):
    """The programs are files of the repository that `machine` builds, and print what its parsers read."""

    def test_both_programs_are_there_and_print_the_lines_the_parsers_read(self):
        with open(os.path.join(machine.NATIVE, "membw.cpp"), encoding="utf-8") as stream:
            membw = stream.read()
        self.assertIn("median %.1f GB/s best %.1f", membw)
        self.assertIn("26112", membw)
        with open(os.path.join(machine.NATIVE, "vram.cpp"), encoding="utf-8") as stream:
            vram = stream.read()
        self.assertIn('report("vram_read"', vram)
        self.assertIn("const uint4* p", vram)  # 16 bytes a read: with 4 the card gave a tenth less than what products of the engines read at
        self.assertIn('printf("FAILED vram check: ', vram)
        self.assertIn('report("pcie_h2d"', vram)
        self.assertIn("median %.1f GB/s best %.1f", vram)

    def test_the_matrix_and_gap_programs_are_there_and_print_the_lines_the_parsers_read(self):
        with open(os.path.join(machine.NATIVE, "matrix.cpp"), encoding="utf-8") as stream:
            matrix = stream.read()
        self.assertIn("__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32", matrix)
        self.assertIn('printf("matrix_tflops: median %.1f TFLOP/s best %.1f (', matrix)
        self.assertIn('printf("matrix_tflops: none (%s has no wmma_f32_16x16x16_bf16: a gfx11 card is needed)\\n"', matrix)
        self.assertIn('printf("matrix_check: %d outputs, largest difference', matrix)
        with open(os.path.join(machine.NATIVE, "gap.cpp"), encoding="utf-8") as stream:
            gap = stream.read()
        self.assertIn('printf("launch_gap: median %.2f us best %.2f (', gap)
        self.assertIn("wall_clock64", gap)

    @unittest.skipUnless(os.path.exists(os.path.join("/", machine.DEFAULT_ROCM, "bin", "hipcc")), "no hipcc")
    def test_the_card_programs_compile_for_a_gfx11_card_without_producing_anything(self):
        rocm = os.path.join("/", machine.DEFAULT_ROCM)
        sources = ("vram.cpp", "matrix.cpp", "gap.cpp")
        with ThreadPoolExecutor(len(sources)) as pool:  # seven seconds each
            made = pool.map(lambda source: subprocess.run(["nice", "-n", "10", os.path.join(rocm, "bin", "hipcc"), "-fsyntax-only", "--offload-arch=gfx1100", os.path.join(machine.NATIVE, source)],
                                                          capture_output=True, text=True, timeout=300, env={**os.environ, "ROCM_PATH": rocm}), sources)  # as `machine` runs it
            for source, done in zip(sources, made):
                self.assertEqual(done.returncode, 0, "%s: %s" % (source, done.stderr[-2000:]))

    @unittest.skipUnless(shutil.which("g++"), "no g++")
    def test_the_ram_program_compiles(self):
        done = subprocess.run(["nice", "-n", "19", "g++", "-fsyntax-only", "-march=native", "-std=c++17", "-pthread", os.path.join(machine.NATIVE, "membw.cpp")],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual((done.returncode, done.stderr), (0, ""))


class CommandTest(MachineBase):
    def run_command(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(["machine", "--root", self.root, *argv])
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def patched(self):
        """The command with a lab of the test, the configuration the fake root has, and a hold that is taken for the measuring."""
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(machine.paths, "lab_root", return_value=self.lab))
        stack.enter_context(mock.patch.object(machine.firemine_config, "load", return_value={"rocm_path": os.path.join(self.root, "opt", "rocm")}))

        @contextlib.contextmanager
        def hold(config, reason, note, on_busy=None):
            yield None

        stack.enter_context(mock.patch.object(series, "hold_gpu", hold))

    def test_it_prints_the_boot_configuration_the_figures_and_the_file(self):
        self.patched()
        code, out, err = self.run_command()
        self.assertEqual((code, err), (0, ""))
        for words in (KERNEL, "BIOS 0703", CPU, "RAM read: 8 threads 70.1 GB/s, 12 threads 74.4 GB/s, 16 threads 73.0 GB/s", "VRAM read: 916.4 GB/s", "PCIe host to card: 28.7 GB/s",
                      "bf16 products on the matrix units: 52.3 TFLOP/s", "Launch gap between dependent kernels: 2.41 us",
                      "avx512_bf16", "file: %s" % os.path.join(self.lab, "machine", self.stored()[0])):
            self.assertIn(words, out)

    def test_the_command_says_what_failed_and_does_not_fail(self):
        self.outputs["matrix"] = (1, "FAILED matrix check\n")
        self.outputs["membw"] = (1, "FAILED: mmap\n")
        self.patched()
        code, out, err = self.run_command()
        self.assertEqual((code, err), (0, ""))
        self.assertIn("RAM read: not measured", out)
        self.assertIn("bf16 products on the matrix units: not measured", out)
        self.assertIn("note: membw failed (exit code 1): FAILED: mmap", out)
        self.assertIn("note: matrix failed (exit code 1): FAILED matrix check", out)
        self.assertIn("VRAM read: 916.4 GB/s", out)

    def test_it_lists_the_power_offs_that_overgear_has_seen_after_the_figures(self):
        """The record of `overgear.powerlog` (`<lab>/power/OFF.jsonl`): the command that says what this PC can do says too what it did to the steps that ran on it."""
        self.patched()
        os.makedirs(os.path.join(self.lab, "power"))
        record = {"id": "b0070002-1", "at": "2026-12-20T01:05:35+01:00", "at_from": "load log", "found": "2026-12-20T01:07:40+01:00", "boot_id": "b0070002-0000-4000-8000-000000000000",
                  "verdict": "power-off", "campaign": "nano", "job": "j12", "job_file": None, "command": "overgear series run nano s3", "step": "series s3 of nano",
                  "ended": "the system journal of that boot has no shutdown in its last lines", "machine_state": None,
                  "load_log": ["2026-12-20T01:05:35+01:00 gpu_w 170 junc 59 mem 70 sclk 1911 busy 99 cpu_c 96 cpu_mhz 5177 load 14.96"]}
        with open(os.path.join(self.lab, "power", "OFF.jsonl"), "w", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        with mock.patch.object(powerlog, "ACTIVE", True), mock.patch.object(powerlog, "journal_tail", return_value=None):
            code, out, err = self.run_command()
        self.assertEqual((code, err), (0, ""))
        self.assertIn("2026-12-20T01:05:35+01:00  power-off (waits for a person: --after-power-off): series s3 of nano, job j12 of nano", out)
        self.assertIn("card 170 W", out)
        self.assertGreater(out.index("power-off"), out.index("file: "))  # after the figures of the machine

    def test_it_says_that_none_was_seen(self):
        self.patched()
        with mock.patch.object(powerlog, "ACTIVE", True), mock.patch.object(powerlog, "journal_tail", return_value=None):
            _, out, _ = self.run_command()
        self.assertIn("power-offs: none seen", out)

    def test_the_command_shows_the_limits_in_force(self):
        """The clock limits against the power-offs (`firemine.limits`): those that are installed and in force, or the user's sentence for one that is not."""
        def said() -> str:
            return self.run_command()[1]

        clocks = "sys/class/drm/card1/device/pp_od_clk_voltage"
        self.patched()
        self.assertIn("clock limits: none for this machine\n", said())
        self.put("etc/firemine/gpu-stability.conf", 'LEVERS="gfxoff runpm profile clock=2500 cpu=4300"\n')
        self.put(clocks, "OD_SCLK:\n0: 500Mhz\n1: 2500Mhz\nOD_MCLK:\n0: 97Mhz\n1: 1250MHz\n")
        for number in range(2):
            self.put("sys/devices/system/cpu/cpufreq/policy%d/scaling_max_freq" % number, "4300000\n")
        self.assertIn("clock limits: card 2500 MHz, processor 4300 MHz, both in force\n", said())
        self.put("etc/firemine/gpu-stability.conf", 'LEVERS="cpu=4300"\n')
        self.assertIn("clock limits: processor 4300 MHz, in force\n", said())
        self.put("etc/firemine/gpu-stability.conf", 'LEVERS="clock=2500"\n')
        os.unlink(os.path.join(self.root, clocks))
        self.assertIn("Il limite di 2500 MHz della scheda video, messo contro gli spegnimenti, non è attivo (adesso: nessun limite).", said())
        os.makedirs(os.path.join(self.root, clocks))  # there, and its read is an error
        self.assertIn("clock limits: what is in force cannot be read now\n", said())

    def test_a_second_call_reads_the_file_and_again_measures_anew(self):
        self.patched()
        self.run_command()
        self.calls.clear()
        code, out, _ = self.run_command()
        self.assertEqual((code, self.calls), (0, []))
        self.assertIn("measured", out)
        self.run_command("--again")
        self.assertTrue(self.ran("membw"))

    def test_the_file_it_replaced_is_said(self):
        self.patched()
        self.run_command()
        self.put("proc/sys/kernel/osrelease", "7.2.10-1-cachyos\n")
        _, out, _ = self.run_command()
        self.assertIn("replaces", out)
        self.assertIn(KERNEL, out)

    def test_a_card_that_holds_an_engine_is_one_line_on_stderr_and_exit_1(self):
        self.patched()
        self.write_vram(21_000_000_000)
        code, out, err = self.run_command()
        self.assertEqual(code, 1)
        self.assertNotIn("RAM read", out)  # the wait for the card is said, no figure is
        self.assertRegex(err, r"^overgear: .*free card")
        self.assertEqual(err.count("\n"), 1)


if __name__ == "__main__":
    unittest.main()
