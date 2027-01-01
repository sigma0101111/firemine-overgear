"""The programs of overgear/native that the checks of the exams run and that need no engine: expert_hints.py (what it says of a log of read-ahead hints), the two libraries for
LD_PRELOAD, madvise_log.c (the hints a program gives the kernel) and vk_dispatches.c (the dispatches it records with Vulkan), settings_page.py, and what the scripts that compile a
program say when it does not compile.

The logs of the verdict are written by hand. The libraries are compiled and loaded into a small program of the test, which gives the hints that an engine would give and asks a
library of the test in place of the Vulkan loader. The checks themselves, on a real build, are what `overgear exams verify` proves."""

from __future__ import annotations

import errno
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

NATIVE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "overgear", "native")


def load():
    spec = importlib.util.spec_from_file_location("expert_hints", os.path.join(NATIVE, "expert_hints.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hints = load()
UP = 0x7F0000000000 + hints.OFFSET
GATE = UP + hints.EXPERTS * hints.EXPERT_BYTES
USED = (1, 4, 6)


def hint(first: int, last: int, error: int = 0, resident: int = 0, faults: int = 0):
    return hints.Hint(first, last, error, resident, faults)


def asked(step: int = hints.STEP_BYTES, experts=USED, aligned: bool = True, **fields) -> list:
    """The hints of a build that asks for every used expert of both nodes from the page it starts in (`aligned`), `step` bytes at a time."""
    found = []
    for base in (UP, GATE):
        for expert in experts:
            begin = base + expert * hints.EXPERT_BYTES
            end = begin + hints.EXPERT_BYTES
            if aligned:
                begin -= begin % hints.PAGE
            while begin < end:
                found.append(hint(begin, min(begin + step, end), **fields))
                begin += step
    return found


class VerdictTest(unittest.TestCase):
    def problems(self, given: list, mode: str = "on") -> list:
        return hints.verdict(given, [UP, GATE], mode)[1]

    def test_the_log_is_read_line_by_line(self):
        given = asked(resident=1, faults=790)
        log = "ggml: a line of its own\n" + "".join("[hint] %x %d %d %d %d\n" % (each.first, each.last - each.first, each.error, each.resident, each.faults) for each in given) + "[hint] not a hint\n"
        self.assertEqual(hints.hints_of(log), given)

    def test_a_kernel_that_does_not_say_what_is_in_ram_measures_nothing(self):
        with self.assertRaises(hints.NotMeasured):
            hints.hints_of("[hint] 7f0000000000 4096 0 -1 790\n")

    def test_every_used_expert_once_is_as_asked(self):
        line, problems = hints.verdict(asked(), [UP, GATE], "on")
        self.assertEqual(problems, [])
        self.assertEqual(line, "hints: 12 (0 refused, 0 late), 6 of 6 used experts whole, 0 unused experts touched")

    def test_the_line_of_a_build_without_the_hint_is_the_one_the_exam_expects_on_its_base(self):
        line, problems = hints.verdict([], [UP, GATE], "on")
        self.assertTrue(line.startswith("hints: 0 (0 refused, 0 late), 0 of 6 used experts whole"))
        self.assertEqual(problems, ["only 0 of the 6 used experts are hinted whole"])

    def test_hints_that_the_kernel_refuses_ask_for_nothing(self):
        """The address of an expert is no page's: the call returns EINVAL, and a log that only counted the calls passed it."""
        line, problems = hints.verdict(asked(aligned=False, error=errno.EINVAL), [UP, GATE], "on")
        self.assertEqual(line, "hints: 12 (12 refused, 0 late), 0 of 6 used experts whole, 0 unused experts touched")
        self.assertEqual(problems, ["the kernel refused 12 hints: Invalid argument", "only 0 of the 6 used experts are hinted whole"])

    def test_hints_for_pages_that_were_read_already_are_late(self):
        late = [each._replace(resident=(each.last - each.first + hints.PAGE - 1) // hints.PAGE) for each in asked()]
        self.assertEqual(self.problems(late), ["12 hints came when their pages were in RAM already: the threads had read them"])
        one_page = [each._replace(resident=1) for each in asked()]  # the page that an expert shares with the one before it
        self.assertEqual(self.problems(one_page), [])

    def test_an_expert_that_is_read_before_the_next_one_is_hinted_is_a_problem(self):
        """Each expert's hint just before its own product: none is late for its own pages, and the reads of the last expert are not queued when the first is waited for."""
        at_least = hints.EXPERT_BYTES // (64 << 10)  # the faults that reading an expert takes when the kernel maps the most pages for each
        in_turn = [each._replace(faults=1000 + at_least * (place // 2)) for place, each in enumerate(asked())]  # two hints an expert
        self.assertEqual(self.problems(in_turn), ["192 page faults came between the hints of one node: the threads read an expert before the kernel was asked for the last one"])
        last = [each._replace(faults=1000 + at_least * (place >= 4)) for place, each in enumerate(asked())]  # one expert read before the last one of the first node is hinted
        self.assertIn("96 page faults came between", self.problems(last)[0])

    def test_the_product_of_a_node_comes_before_the_hints_of_the_next_and_a_program_has_faults_of_its_own(self):
        given = [each._replace(faults=1000 + 3 * hints.EXPERT_BYTES // hints.PAGE * (each.first > GATE) + place) for place, each in enumerate(asked())]
        self.assertEqual(self.problems(given), [])

    def test_an_expert_left_out_or_cut_short_is_a_problem(self):
        self.assertIn("only 4 of the 6 used experts", self.problems(asked(experts=(1, 4)))[0])
        self.assertIn("only 5 of the 6 used experts", self.problems(asked()[:-1])[0])

    def test_an_unused_expert_is_a_problem_and_the_page_it_shares_with_a_used_one_is_not(self):
        self.assertEqual(self.problems(asked() + [hint(UP, UP + 3 * hints.PAGE)]), ["1 experts that no token uses are hinted"])
        shared = asked()[0]
        self.assertLess(shared.first, UP + hints.EXPERT_BYTES)  # the hint of expert 1 starts inside expert 0

    def test_a_byte_asked_for_twice_is_a_problem(self):
        self.assertEqual(self.problems(asked() + asked()[:1]), ["%d bytes are hinted more than once" % hints.STEP_BYTES])

    def test_a_long_step_is_a_problem_and_less_than_a_page_more_is_not(self):
        self.assertIn("longer than a step", self.problems(asked(step=2 * hints.STEP_BYTES))[0])
        longer = [each._replace(last=each.last + hints.OFFSET) for each in asked()]  # each step ends where the unaligned one would
        self.assertEqual(self.problems(longer), [])

    def test_without_the_variable_no_hint_is_as_asked_and_one_is_a_problem(self):
        self.assertEqual(self.problems([], "off"), [])
        self.assertEqual(self.problems(asked()[:1], "off"), ["1 hints without GGML_CPU_MOE_WILLNEED"])


@unittest.skipUnless(shutil.which("cc"), "no cc")
class PreloadedTest(unittest.TestCase):
    """The two libraries, compiled as the checks compile them, in front of the functions that a program of the test calls."""

    HINTS = """
import ctypes, mmap, sys
page, name = mmap.PAGESIZE, sys.argv[1]
with open(name, "wb") as stream:
    stream.truncate(64 * page)
with open(name, "rb") as stream:
    mapped = mmap.mmap(stream.fileno(), 64 * page, access=mmap.ACCESS_COPY)
start = ctypes.addressof(ctypes.c_char.from_buffer(mapped))
libc = ctypes.CDLL(None, use_errno=True)
libc.madvise.argtypes = libc.posix_madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
WILLNEED, RANDOM = 3, 1
print(libc.madvise(start + 32, page, WILLNEED), ctypes.get_errno())  # inside a page
print(libc.madvise(start + 32 * page, 2 * page, WILLNEED))           # before its pages are read
bytes(mapped[40 * page:44 * page])
print(libc.posix_madvise(start + 40 * page, 4 * page, WILLNEED))     # after
print(libc.madvise(start, page, RANDOM))                             # another advice
"""
    ORDERS = """
import ctypes, mmap, sys
name, order = sys.argv[1:3]
offset, experts, size, step, page = map(int, sys.argv[3:])
with open(name, "wb") as stream:
    stream.truncate(offset + 2 * experts * size)
with open(name, "rb") as stream:
    mapped = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
start = ctypes.addressof(ctypes.c_char.from_buffer(mapped))
libc = ctypes.CDLL(None)
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
def hint(begin, end):
    for at in range((start + begin) // page * page, start + end, step):
        assert libc.madvise(at, min(step, start + end - at), 3) == 0
for node in range(2):
    used = [(offset + (node * experts + expert) * size, offset + (node * experts + expert + 1) * size) for expert in (1, 4, 6)]
    if order == "together":
        for begin, end in used:
            hint(begin, end)
    for begin, end in used:
        if order == "in turn":
            hint(begin, end)
        sum(mapped[begin:end:page])  # the product: it reads every page
print(start + offset)
"""
    LOADER = """
#include <stdint.h>
#include <string.h>
typedef void (*any_function)(void);
static uint32_t recorded;
static void dispatch(void * commands, uint32_t x, uint32_t y, uint32_t z) { (void) commands; recorded += x * y * z; }
static uint32_t total(void) { return recorded; }
any_function vkGetDeviceProcAddr(void * device, const char * name) {
    (void) device;
    return strcmp(name, "vkCmdDispatch") == 0 ? (any_function) dispatch : strcmp(name, "total") == 0 ? (any_function) total : 0;
}
any_function vkGetInstanceProcAddr(void * instance, const char * name) {
    return strcmp(name, "vkGetDeviceProcAddr") == 0 ? (any_function) vkGetDeviceProcAddr : vkGetDeviceProcAddr(instance, name);
}
"""
    DISPATCHES = """
import ctypes
loader = ctypes.CDLL(None)
loader.vkGetInstanceProcAddr.restype, loader.vkGetInstanceProcAddr.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p]
ask = lambda name: loader.vkGetInstanceProcAddr(None, name)
record = ctypes.CFUNCTYPE(None, ctypes.c_void_p, *[ctypes.c_uint32] * 3)
record(ask(b"vkCmdDispatch"))(None, 24, 32, 1)
of_device = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(ask(b"vkGetDeviceProcAddr"))
record(of_device(None, b"vkCmdDispatch"))(None, 1, 2, 3)
print(ctypes.CFUNCTYPE(ctypes.c_uint32)(ask(b"total"))(), ask(b"vkCmdCopyBuffer"))
"""

    def setUp(self):
        found = tempfile.TemporaryDirectory()
        self.addCleanup(found.cleanup)
        self.scratch = found.name

    def library(self, source: str, name: str) -> str:
        path = os.path.join(self.scratch, name + ".so")
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-o", path, source], check=True)
        return path

    def run_with(self, libraries: list, program: str, *arguments: str) -> subprocess.CompletedProcess:
        done = subprocess.run([sys.executable, "-I", "-c", program, *arguments], env={**os.environ, "LD_PRELOAD": " ".join(libraries)}, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done

    def test_a_hint_is_logged_with_the_kernels_answer_and_the_pages_that_were_in_ram(self):
        done = self.run_with([self.library(os.path.join(NATIVE, "madvise_log.c"), "hints")], self.HINTS, os.path.join(self.scratch, "experts.bin"))
        self.assertEqual(done.stdout.split("\n")[:4], ["-1 %d" % errno.EINVAL, "0", "0", "0"])  # each call answers as the kernel does
        found = hints.hints_of(done.stderr)
        self.assertEqual([(each.last - each.first, each.error) for each in found], [(4096, errno.EINVAL), (8192, 0), (16384, 0)])  # three hints, and not the other advice
        self.assertEqual(found[2].resident, 4)
        self.assertEqual(found[1].resident, 0)
        self.assertGreater(found[2].faults, found[1].faults)  # the pages that were read between the two

    def test_the_hints_of_a_node_come_together_or_in_turn_with_the_products(self):
        library = self.library(os.path.join(NATIVE, "madvise_log.c"), "hints")
        for order, said in (("together", r"^$"), ("in turn", r"^[0-9]+ page faults came between the hints of one node: ")):
            with self.subTest(order):
                done = self.run_with([library], self.ORDERS, os.path.join(self.scratch, "experts.bin"), order,
                                     *map(str, (hints.OFFSET, hints.EXPERTS, hints.EXPERT_BYTES, hints.STEP_BYTES, hints.PAGE)))
                first = int(done.stdout)
                line, problems = hints.verdict(hints.hints_of(done.stderr), [first, first + hints.EXPERTS * hints.EXPERT_BYTES], "on")
                self.assertEqual(line, "hints: 12 (0 refused, 0 late), 6 of 6 used experts whole, 0 unused experts touched")  # the same line in both orders
                self.assertRegex("\n".join(problems), said)

    def test_a_dispatch_is_logged_whichever_way_the_program_asked_for_the_function(self):
        fake = os.path.join(self.scratch, "loader.c")
        with open(fake, "w", encoding="utf-8") as stream:
            stream.write(self.LOADER)
        done = self.run_with([self.library(os.path.join(NATIVE, "vk_dispatches.c"), "dispatches"), self.library(fake, "loader")], self.DISPATCHES)
        self.assertEqual(done.stderr, "[dispatch] 24 32 1\n[dispatch] 1 2 3\n")
        self.assertEqual(done.stdout, "774 None\n")  # both calls reached the function behind, and a name that it does not have is still not there


class SettingsPageTest(unittest.TestCase):
    """settings_page.py renders the page with the tool of the tree that it is given, and changes nothing in it."""

    TOOL = """
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
REGISTER = ROOT / "register.json"
SETTINGS_PAGE = "PAGE.md"
def render_page(entries):
    return "# Settings (%d)\\n" % len(entries) + "".join("- %s\\n" % entry["name"] for entry in entries)
"""

    def test_the_page_is_compared_with_the_one_that_the_register_gives(self):
        with tempfile.TemporaryDirectory() as tree:
            for name, text in (("tools/settings_register.py", self.TOOL), ("register.json", '{"settings": [{"name": "A"}, {"name": "B"}]}'), ("PAGE.md", "# Settings (2)\n- A\n- B\n")):
                os.makedirs(os.path.dirname(os.path.join(tree, name)), exist_ok=True)
                with open(os.path.join(tree, name), "w", encoding="utf-8") as stream:
                    stream.write(text)
            command = [sys.executable, "-I", "-B", os.path.join(NATIVE, "settings_page.py"), tree]
            done = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertEqual((done.returncode, done.stdout), (0, "the page is the register's: 4 lines\n"), done.stderr)
            with open(os.path.join(tree, "PAGE.md"), "w", encoding="utf-8") as stream:
                stream.write("# Settings (1)\n- A\n")
            done = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 1, done.stderr)
            self.assertIn("-# Settings (1)\n+# Settings (2)\n", done.stdout)
            self.assertIn("+- B\n", done.stdout)
            with open(os.path.join(tree, "PAGE.md"), encoding="utf-8") as stream:
                self.assertEqual(stream.read(), "# Settings (1)\n- A\n")


@unittest.skipUnless(shutil.which("c++"), "no c++")
class CompiledProgramTest(unittest.TestCase):
    """A program that does not compile has measured nothing, and its check must not read as one that failed (`base_exit`)."""

    def test_a_program_that_does_not_compile_exits_2(self):
        with tempfile.TemporaryDirectory() as out:
            nowhere = os.path.join(out, "no-such-build")
            for script, arguments in (("llama_program.sh", [os.path.join(NATIVE, "batched_add.cpp"), nowhere, nowhere, out, "CPU"]), ("same_logits.sh", [nowhere, nowhere, nowhere, nowhere, out, "qwen4exp"])):
                with self.subTest(script):
                    done = subprocess.run(["bash", os.path.join(NATIVE, script), *arguments], capture_output=True, text=True, timeout=60)
                    self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                    self.assertIn("nothing was measured", done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
