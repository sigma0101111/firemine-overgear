"""overgear.reach: whether a change reached the compiled code, with object files that the tests write byte by byte (a 64-bit ELF with the sections they name), builds that are
directories of them, and the check as the scout's tables run it. No compiler, no GPU."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import struct
import tempfile
import unittest

from overgear import checks, reach, scout

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "reach.json")
SHADERS = "ggml/src/ggml-vulkan/"  # where a Vulkan build has the generated sources of its shaders
CARD = "KHR_coopmat"  # what llama.cpp says of the matrix cores of the RX 7900 XTX
BUNDLE = b"__CLANG_OFFLOAD_BUNDLE__"


def elf(sections: dict) -> bytes:
    """A 64-bit little-endian ELF object (no program header, no symbols) whose sections are `sections` (name -> content); a name that starts `nobits:` has no content in the file."""
    names = b"\0"
    entries = [(0, 0, 0, 0)]
    body = b""
    base = 64
    for name, content in sections.items():
        nobits = name.startswith("nobits:")
        name = name.removeprefix("nobits:")
        entries.append((len(names), 8 if nobits else 1, base + len(body), len(content)))
        names += name.encode() + b"\0"
        if not nobits:
            body += content
    entries.append((len(names), 3, base + len(body), len(names) + len(".shstrtab") + 1))
    names += b".shstrtab\0"
    entries[-1] = (entries[-1][0], 3, base + len(body), len(names))
    body += names
    table_at = base + len(body)
    table = b"".join(struct.pack("<IIQQQQIIQQ", name, kind, 0, 0, offset, size, 0, 0, 1, 0) for name, kind, offset, size in entries)
    header = bytearray(64)
    header[:4], header[4], header[5] = b"\x7fELF", 2, 1
    struct.pack_into("<Q", header, 0x28, table_at)
    struct.pack_into("<HHH", header, 0x3A, 64, len(entries), len(entries) - 1)
    return bytes(header) + body + table


def bundle(*entries: tuple) -> bytes:
    """A clang offload bundle of `entries` (name, content): the magic, their number, and for each its offset, size and name, then the contents."""
    head = BUNDLE + struct.pack("<Q", len(entries))
    cursor = len(head) + sum(24 + len(name) for name, _ in entries)
    cursor += -cursor % 4096
    table, body = b"", b""
    for name, content in entries:
        table += struct.pack("<QQQ", cursor + len(body), len(content), len(name)) + name
        body += content
    return head + table + b"\0" * (cursor - len(head) - len(table)) + body


def source(shaders: dict) -> bytes:
    """A generated source of the Vulkan backend with `shaders` (name -> the bytes of its SPIR-V), as `vulkan-shaders-gen` writes it."""
    return b"".join(b"const uint64_t %s_len = %d;\nconst unsigned char %s_data[%d] = {\n%s\n};\n\n" % (name.encode(), len(code), name.encode(), len(code), b",".join(b"0x%x" % byte for byte in code))
                    for name, code in shaders.items())


class ReachBase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = os.path.realpath(scratch.name)
        self.variant = os.path.join(self.root, "variant", "build")
        self.base = os.path.join(self.root, "base", "build")

    def put(self, build: str, path: str, data: bytes) -> str:
        full = os.path.join(build, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as stream:
            stream.write(data)
        return full

    def both(self, path: str, variant: bytes, base: bytes) -> None:
        self.put(self.variant, path, variant)
        self.put(self.base, path, base)

    def run_main(self, *argv) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = reach.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def code(self, path: str = "src/CMakeFiles/llama.dir/llama.cpp.o") -> str:
        return os.path.join(self.variant, path)


class DigestTest(ReachBase):
    def test_the_code_is_the_same_wherever_the_object_was_made_and_the_paths_it_holds_are_not_code(self):
        """The object of a unit holds the path it was compiled from in its strings (`__FILE__`), not in its code, where an address is a relocation: two builds of one source
        in two directories have one `.text`, and different strings and another symbol table."""
        text = b"\x55\x48\x89\xe5" * 40
        first = self.put(self.variant, "a.o", elf({".text": text, ".data": b"\1\2", ".rodata.str1.1": b"/lab/code/c9/tree/ggml.c\0", ".symtab": b"one"}))
        second = self.put(self.base, "a.o", elf({".text": text, ".data": b"\1\2", ".rodata.str1.1": b"/lab/variants/base/tree/ggml.c\0", ".symtab": b"two"}))
        self.assertEqual(reach.code_digest(first), reach.code_digest(second))

    def test_other_code_or_other_data_is_a_change_and_so_is_a_section_that_is_new(self):
        reference = reach.code_digest(self.put(self.variant, "a.o", elf({".text": b"AAAA", ".data": b"x"})))
        for why, sections in (("code", {".text": b"AAAB", ".data": b"x"}), ("data", {".text": b"AAAA", ".data": b"y"}),
                              ("a section of code that is new", {".text": b"AAAA", ".data": b"x", ".text.unlikely": b"z"}),
                              ("data that moved to another section", {".text": b"AAAA", ".data.rel.ro": b"x"})):
            with self.subTest(why):
                self.assertNotEqual(reach.code_digest(self.put(self.base, "b.o", elf(sections))), reference)
        same = reach.code_digest(self.put(self.base, "c.o", elf({".text": b"AAAA", ".data": b"x", ".bss": b"", "nobits:.tbss": b"\0" * 8})))
        self.assertEqual(same, reference)  # a section without content in the file says nothing

    def test_a_constant_that_the_code_reads_is_code_and_a_string_is_not(self):
        """The compiler puts a number like `kv_mib * std::sqrt(n_rows) < 6000.0` and a table of numbers beside the code, in `.rodata`: a commit that changes the threshold alone has the `.text` of before."""
        parts = {".text": b"AAAA", ".rodata": b"\1\2\3\4", ".rodata.cst8": b"6000.0..", ".rodata.str1.1": b"/lab/code/c9/tree/ggml.c\0"}
        reference = reach.code_digest(self.put(self.variant, "a.o", elf(parts)))
        for why, changed in (("a number", {".rodata.cst8": b"8000.0.."}), ("a table", {".rodata": b"\1\2\3\5"})):
            with self.subTest(why):
                self.assertNotEqual(reach.code_digest(self.put(self.base, "b.o", elf({**parts, **changed}))), reference)
        self.assertEqual(reach.code_digest(self.put(self.base, "c.o", elf({**parts, ".rodata.str1.1": b"/lab/variants/base/tree/ggml.c\0", ".rodata.str1.8": b"longer\0"}))), reference)

    def test_a_constant_of_the_device_code_is_code_too(self):
        def kernel(constant: bytes) -> bytes:
            return elf({".text": b"H", ".hip_fatbin": bundle((b"hipv4-amdgcn-amd-amdhsa--gfx1100", elf({".text": b"KERNEL", ".rodata": constant, ".rodata.str1.1": b"/x/" + constant})))})
        self.assertNotEqual(reach.code_digest(self.put(self.variant, "k.o", kernel(b"1.25"))), reach.code_digest(self.put(self.base, "k.o", kernel(b"1.75"))))

    def test_the_device_code_of_a_hip_object_is_the_text_of_its_gpu_object_and_not_the_bytes_of_the_bundle(self):
        """A HIP object's `.hip_fatbin` bundles one object for the GPU, whose strings and notes hold a hash of the unit's path: only its `.text` is the code."""
        host = (b"host-x86_64-unknown-linux-gnu-", b"")
        first = self.put(self.variant, "k.o", elf({".text": b"H", ".hip_fatbin": bundle(host, (b"hipv4-amdgcn-amd-amdhsa--gfx1100", elf({".text": b"KERNEL", ".note": b"cuid-1"})))}))
        same = self.put(self.base, "k.o", elf({".text": b"H", ".hip_fatbin": bundle(host, (b"hipv4-amdgcn-amd-amdhsa--gfx1100", elf({".text": b"KERNEL", ".note": b"cuid-2"})))}))
        other = self.put(self.base, "k2.o", elf({".text": b"H", ".hip_fatbin": bundle(host, (b"hipv4-amdgcn-amd-amdhsa--gfx1100", elf({".text": b"KERNEL2", ".note": b"cuid-1"})))}))
        self.assertEqual(reach.code_digest(first), reach.code_digest(same))
        self.assertNotEqual(reach.code_digest(first), reach.code_digest(other))
        # a fatbin that is not a bundle (a compressed one) is compared by its bytes: exact, and as sensitive to the path as the object is
        packed = (self.put(self.variant, "p.o", elf({".hip_fatbin": b"CCOB1"})), self.put(self.base, "p.o", elf({".hip_fatbin": b"CCOB2"})))
        self.assertNotEqual(reach.code_digest(packed[0]), reach.code_digest(packed[1]))

    def test_a_file_that_is_not_an_elf_object_is_an_error_that_names_it(self):
        for why, data in (("text", b"not an object"), ("32 bits", b"\x7fELF\x01\x01" + b"\0" * 80), ("a table that is cut", elf({".text": b"A"})[:70])):
            with self.subTest(why):
                path = self.put(self.variant, "bad.o", data)
                with self.assertRaisesRegex(reach.ReachError, "bad.o"):
                    reach.code_digest(path)


class CompareTest(ReachBase):
    def test_what_is_the_same_in_both_builds_is_no_change(self):
        for unit in ("ggml/src/CMakeFiles/ggml-base.dir/ggml.c.o", "src/CMakeFiles/llama.dir/llama.cpp.o"):
            self.both(unit, elf({".text": b"code", ".rodata.str1.1": b"/variant/%s" % unit.encode()}), elf({".text": b"code", ".rodata.str1.1": b"/base/%s" % unit.encode()}))
        self.both("ggml/src/ggml-vulkan/add.comp.cpp", b"const unsigned char add_data[] = {0x3,0x2};", b"const unsigned char add_data[] = {0x3,0x2};")
        self.assertEqual(reach.compare(self.variant, self.base), reach.Changed([], [], [], 3))

    def test_one_unit_with_other_code_is_a_change_and_is_named(self):
        self.both("src/CMakeFiles/llama.dir/llama.cpp.o", elf({".text": b"code"}), elf({".text": b"code"}))
        self.both("src/CMakeFiles/llama.dir/llama-context.cpp.o", elf({".text": b"new"}), elf({".text": b"old"}))
        self.assertEqual(reach.compare(self.variant, self.base), reach.Changed(["src/CMakeFiles/llama.dir/llama-context.cpp.o: other code"], [], [], 2))

    def test_a_unit_that_is_new_and_a_shader_that_is_other_are_changes(self):
        self.both("src/CMakeFiles/llama.dir/llama.cpp.o", elf({".text": b"code"}), elf({".text": b"code"}))
        self.put(self.variant, "src/CMakeFiles/llama.dir/llama-moe-cache.cpp.o", elf({".text": b"cache"}))
        self.both(SHADERS + "flash_attn.comp.cpp", source({"flash_attn": b"\1\2", "flash_attn_cm1": b"\5"}), source({"flash_attn": b"\1\3", "flash_attn_cm1": b"\5"}))
        self.both(SHADERS + "add.comp.cpp", source({"add": b"\1"}), source({"add": b"\1"}))
        found = reach.compare(self.variant, self.base)
        self.assertEqual(found, reach.Changed(["src/CMakeFiles/llama.dir/llama-moe-cache.cpp.o: an object the base does not have"], [SHADERS + "flash_attn.comp.cpp: another shader"], ["flash_attn"], 4))
        self.assertEqual(found.differing, found.other + found.sources)

    def test_a_shader_that_is_new_and_one_that_is_gone_are_named_too(self):
        self.both("src/a.o", elf({".text": b"a"}), elf({".text": b"a"}))
        self.both(SHADERS + "mul_mm.comp.cpp", source({"matmul_f32": b"\1", "matmul_q2_0": b"\2"}), source({"matmul_f32": b"\1", "matmul_q4_0": b"\2"}))
        self.put(self.variant, SHADERS + "one.comp.cpp", source({"one": b"\1"}))
        self.put(self.base, SHADERS + "two.comp.cpp", source({"two": b"\1"}))
        self.assertEqual(reach.compare(self.variant, self.base).shaders, ["matmul_q2_0", "matmul_q4_0", "one", "two"])

    def test_what_only_the_base_has_is_a_change_and_a_source_whose_shaders_are_the_same_is_no_shader(self):
        """Whoever leaves a job out because of the shaders that it changes must be told of everything else that it changes."""
        self.both("src/a.o", elf({".text": b"a"}), elf({".text": b"a"}))
        self.put(self.base, "src/old.o", elf({".text": b"old"}))
        self.both(SHADERS + "add.comp.cpp", b"#define FAST 1\n" + source({"add": b"\1"}), source({"add": b"\1"}))
        self.assertEqual(reach.compare(self.variant, self.base), reach.Changed(["src/old.o: an object that only the base has", SHADERS + "add.comp.cpp: another source with the same shaders"], [], [], 3))

    def test_a_source_with_another_shader_and_another_table_is_no_change_of_shaders_alone(self):
        """A generated source also holds the tables that say which shader is taken (`arr_dmmv_q4_k_f32_f32_data` of mul_mat_vec, `add_data` of add): a commit to the generator can change one of them beside a shader that never runs."""
        table = b"const void * arr_dmmv_q4_k_f32_f32_data[3] = {mul_mat_vec_q4_k_f32_f32_data, %s};\nconst uint64_t arr_dmmv_q4_k_f32_f32_len[3] = {mul_mat_vec_q4_k_f32_f32_len, %s};\n"
        self.both("src/a.o", elf({".text": b"a"}), elf({".text": b"a"}))
        self.both(SHADERS + "mul_mat_vec.comp.cpp", source({"mul_mat_vec_iq3_s_f32_f32": b"\1"}) + table % (b"x_data", b"x_len"), source({"mul_mat_vec_iq3_s_f32_f32": b"\2\3"}) + table % (b"y_data", b"y_len"))
        found = reach.compare(self.variant, self.base)
        self.assertEqual(found, reach.Changed([SHADERS + "mul_mat_vec.comp.cpp: another shader, and more than its shaders"], [], ["mul_mat_vec_iq3_s_f32_f32"], 2))

    def test_a_source_with_another_shader_and_the_same_table_is_a_change_of_shaders_alone(self):
        """A shader more or less, or a longer one, brings its own lines (its length, an empty line): they are the shader's. So is the whole of a source that is new (c29: `flash_attn_cm1_flip.comp.cpp`)."""
        table = b'#include "ggml-vulkan-shaders.hpp"\n\nconst void * add_data[2] = {add_f32_data, add_f16_data};\n'
        self.both("src/a.o", elf({".text": b"a"}), elf({".text": b"a"}))
        self.both(SHADERS + "add.comp.cpp", table + source({"add_f32": b"\1", "add_f16": b"\1\2", "add_iq3_s": b"\1"}), table + source({"add_f32": b"\1", "add_f16": b"\1\3\4"}))
        self.put(self.variant, SHADERS + "flip.comp.cpp", b'#include "ggml-vulkan-shaders.hpp"\n\n' + source({"flip": b"\1"}))
        self.assertEqual(reach.compare(self.variant, self.base),
                         reach.Changed([], [SHADERS + "add.comp.cpp: another shader", SHADERS + "flip.comp.cpp: another shader"], ["add_f16", "add_iq3_s", "flip"], 3))

    def test_the_object_of_a_generated_source_is_not_compared_beside_the_source(self):
        """Its shaders are its constants, so it differs whenever one of them does, and the source says which."""
        self.both("src/a.o", elf({".text": b"a"}), elf({".text": b"a"}))
        self.both(SHADERS + "mul_mm_cm2.comp.cpp", source({"matmul_f16_cm2": b"\1"}), source({"matmul_f16_cm2": b"\2"}))
        self.both(SHADERS + "CMakeFiles/ggml-vulkan.dir/mul_mm_cm2.comp.cpp.o", elf({".text": b"", ".rodata": b"\1"}), elf({".text": b"", ".rodata": b"\2"}))
        self.assertEqual(reach.compare(self.variant, self.base), reach.Changed([], [SHADERS + "mul_mm_cm2.comp.cpp: another shader"], ["matmul_f16_cm2"], 2))

    def test_the_tests_of_the_engine_are_not_the_engine(self):
        """`test-backend-ops` is built by every build, and a test case added to it made a CUDA-only commit a job (c9, c15 of the first scouted night: 47 minutes of the GPU)."""
        self.both("src/CMakeFiles/llama.dir/llama.cpp.o", elf({".text": b"code"}), elf({".text": b"code"}))
        for unit in ("tests/CMakeFiles/test-backend-ops.dir/test-backend-ops.cpp.o", "CMakeFiles/gdn_parity.dir/src/kernels/gdn_parity.cpp.o",
                     "CMakeFiles/nc_unit_test.dir/src/nc_unit_test.cpp.o", "CMakeFiles/test-grammar.dir/test-grammar.cpp.o", "CMakeFiles/CMakeScratch/probe.o"):
            self.both(unit, elf({".text": b"new"}), elf({".text": b"old"}))
        self.assertEqual(reach.compare(self.variant, self.base), reach.Changed([], [], [], 1))

    def test_the_generator_of_the_shaders_and_the_web_page_are_not_the_engine(self):
        """What the generator writes is compared by itself. The build downloads the newest page of upstream's server, so the page of a job differs from that of a base that was built the day before, whatever the commit is
        (c44, c45: the bases of 2026-12-29 at 18:20, the jobs of the 30th at 03:33)."""
        self.both("src/CMakeFiles/llama.dir/llama.cpp.o", elf({".text": b"code"}), elf({".text": b"code"}))
        for unit in (SHADERS + "vulkan-shaders-gen-prefix/src/vulkan-shaders-gen-build/CMakeFiles/vulkan-shaders-gen.dir/vulkan-shaders-gen.cpp.o", "ui/apps/chat/CMakeFiles/llama-ui.dir/ui.cpp.o"):
            self.both(unit, elf({".text": b"new"}), elf({".text": b"old"}))
        self.assertEqual(reach.compare(self.variant, self.base), reach.Changed([], [], [], 1))

    def test_a_build_with_no_object_has_nothing_to_compare(self):
        self.both("src/a.o", elf({".text": b"a"}), elf({".text": b"a"}))
        for empty in (self.variant, self.base):
            with self.subTest(empty=os.path.basename(os.path.dirname(empty))):
                other = os.path.join(self.root, "empty")
                os.makedirs(other, exist_ok=True)
                with self.assertRaisesRegex(reach.ReachError, "no object file in .*empty"):
                    reach.compare(other, self.base) if empty == self.variant else reach.compare(self.variant, other)

    def test_the_build_of_the_base_is_the_base_binaries_less_the_part_below_the_variants_build(self):
        self.assertEqual(reach.base_build("/v/build", "/v/build/bin", "/b/build/bin"), "/b/build")
        self.assertEqual(reach.base_build("/v/build", "/v/build", "/b/build"), "/b/build")
        self.assertEqual(reach.base_build("/v/build", "/v/build/bin/", "/b/build/bin/"), "/b/build")
        with self.assertRaisesRegex(reach.ReachError, "not laid out as the variant's are"):
            reach.base_build("/v/build", "/v/build/bin", "/b/build/server")


class NeverRunsTest(ReachBase):
    """The rule that leaves the series of a scouted job out, on what the builds of recorded jobs changed (b11: c30 to c35, measured with the BF16 model; b14: c42 to c48, with the Q4_K_M model and its drafter)."""

    @classmethod
    def setUpClass(cls):
        with open(FIXTURE, encoding="utf-8") as stream:
            cls.recorded = json.load(stream)
        cls.bf16, cls.q4 = cls.recorded["weights"]["bf16"], cls.recorded["weights"]["q4_k_m with its drafter"]

    def changed(self, job: str) -> reach.Changed:
        """What `reach.compare` says of two builds that differ in what those of the job `job` differed in."""
        self.both("src/CMakeFiles/llama.dir/llama.cpp.o", elf({".text": b"code"}), elf({".text": b"code"}))
        for unit in self.recorded["jobs"][job]["objects"]:
            self.both(unit, elf({".text": b"new"}), elf({".text": b"old"}))
        names = self.recorded["jobs"][job]["shaders"]
        self.both(SHADERS + "mul_mm.comp.cpp", source({"matmul_f32_f32": b"\1", **{name: b"\2" for name in names}}), source({"matmul_f32_f32": b"\1", **{name: b"\3" for name in names}}))
        found = reach.compare(self.variant, self.base)
        self.assertEqual(found.shaders, sorted(names))
        return found

    def why(self, job: str, weights, cores=CARD) -> str | None:
        found = self.changed(job)
        return None if found.other else reach.never_runs(found.shaders, weights, cores)

    def test_shaders_that_need_cooperative_matrix_2_never_run_on_this_card(self):
        for job, count in (("c34", 80), ("c45", 40)):
            for weights in (self.bf16, self.q4, None):
                with self.subTest(job, weights=weights):
                    self.no_builds()
                    self.assertEqual(self.why(job, weights), "%d need cooperative matrix 2, which the card does not have (its matrix cores are %s)" % (count, CARD))

    def test_shaders_for_weights_that_no_file_of_the_start_has_never_run(self):
        for weights in (self.bf16, self.q4):
            self.no_builds()
            self.assertEqual(self.why("c35", weights), "76 are for weights in iq3_s, iq3_xxs, which no file of the start has")

    def test_a_commit_that_changes_what_the_start_runs_is_measured(self):
        for job, weights in (("c30", self.bf16), ("c31", self.bf16), ("c32", self.bf16), ("c33", self.bf16), ("c39", self.q4), ("c42", self.q4), ("c43", self.q4), ("c47", self.q4), ("c48", self.q4),
                             ("c35", [*self.bf16, "iq3_s"]), ("c35", ["f32", "iq3_xxs"])):
            with self.subTest(job, weights=weights):
                self.no_builds()
                self.assertIsNone(self.why(job, weights))

    def test_a_commit_whose_files_make_shaders_alone_is_the_only_one_that_is_looked_at(self):
        """The files of the recorded commits: c34, c35 and c45 name no other source, and a port of c48 that leaves its C++ files out would leave its shaders for cooperative matrix 2 alone in the build."""
        folder = "ggml/src/ggml-vulkan/"
        shaders = folder + "vulkan-shaders/"
        for job, files, alone in (("c34", [shaders + "dequant_funcs_cm2.glsl", shaders + "mul_mm_cm2.comp"], True), ("c35", [shaders + "mul_mm_funcs.glsl", shaders + "vulkan-shaders-gen.cpp"], True),
                                  ("c45", [shaders + "mul_mm_cm2.comp", "tests/test-backend-ops/gemm.cpp"], True), ("c48", [folder + "ggml-vulkan.cpp", shaders + "mul_mm_cm2.comp"], False),
                                  ("c30", [folder + "ggml-vulkan.cpp", shaders + "mul_mmq.comp", shaders + "vulkan-shaders-gen.cpp"], False), ("c31", ["ggml/src/ggml-cpu/ggml-cpu.c"], False),
                                  ("a build file", [folder + "CMakeLists.txt", shaders + "mul_mm_cm2.comp"], False), ("a document", ["docs/ops.md", shaders + "mul_mm_cm2.comp"], True), ("no file", [], False)):
            with self.subTest(job):
                self.assertEqual(reach.makes_only_shaders(files), alone)

    def test_a_commit_that_reached_the_web_page_alone_reached_nothing(self):
        """c44 changes a CUDA file: `reaches-build` passed on the page that its build downloaded."""
        self.assertEqual(self.changed("c44").differing, [])

    def test_in_doubt_the_job_is_measured(self):
        cm2, iq3 = ["matmul_f16_cm2"], ["mul_mat_vec_iq3_s_f32_f32"]
        for why, shaders, weights, cores in (("a card that has it", cm2, self.q4, "NV_coopmat2"), ("one that has more of it", cm2, self.q4, "NV_coopmat2v"), ("a card that nobody could ask", cm2, self.q4, None),
                                             ("a word that is not known", cm2, self.q4, "KHR_coopmat3"), ("a start whose files are not known", iq3, None, CARD), ("no shader", [], self.q4, CARD),
                                             ("one shader that runs", [*cm2, "add"], self.q4, CARD), ("a name without a type", ["matmul_quant_f32"], self.q4, CARD),
                                             ("a type that a plain tensor has", ["matmul_bf16", "cpy_f32_f16"], ["q4_k"], CARD), ("two types of which one is there", ["cpy_iq3_s_q4_k"], self.q4, CARD),
                                             ("the type that the engine makes of the other factor", ["quantize_q8_1"], self.q4, CARD), ("letters that are part of another word", ["matmul_iq3_snr"], self.q4, CARD)):
            with self.subTest(why):
                self.assertIsNone(reach.never_runs(shaders, weights, cores))

    def test_each_shader_has_its_own_reason(self):
        self.assertEqual(reach.never_runs(["matmul_iq3_s_f32_cm2", "matmul_iq3_s_f32", "get_rows_q2_k", "matmul_f16_cm2"], self.q4, CARD),
                         "2 need cooperative matrix 2, which the card does not have (its matrix cores are KHR_coopmat), and 2 are for weights in iq3_s, q2_k, which no file of the start has")
        self.assertEqual(reach.never_runs(["matmul_iq3_s_f32_cm2"], self.q4, None), "1 is for weights in iq3_s, which no file of the start has")  # a card that nobody could ask is no doubt here

    def test_the_card_is_read_from_the_line_that_the_engine_prints(self):
        line = ("ggml_vulkan: 0 = AMD Radeon RX 7900 XTX (RADV NAVI31) (radv) | uma: 0 | rebar: 1 | fp16: dot2 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 1 | "
                "matrix cores: %s\n")
        self.assertEqual(reach.matrix_cores("ggml_vulkan: Found 1 Vulkan devices:\n" + line % CARD + "error: no device named 'none'\n"), CARD)
        self.assertIsNone(reach.matrix_cores("error: no device\n"))
        self.assertIsNone(reach.matrix_cores(line % "none" + line % CARD))  # two cards that differ: which of them the engine takes is not said here

    def no_builds(self) -> None:
        """The two builds of a subtest are gone before the next one makes its own."""
        for build in (self.variant, self.base):
            shutil.rmtree(build, ignore_errors=True)


class MainTest(ReachBase):
    def build_with(self, variant_text: bytes, base_text: bytes) -> tuple:
        self.both("src/CMakeFiles/llama.dir/llama.cpp.o", elf({".text": variant_text}), elf({".text": base_text}))
        os.makedirs(os.path.join(self.variant, "bin"), exist_ok=True)
        os.makedirs(os.path.join(self.base, "bin"), exist_ok=True)
        return self.variant, os.path.join(self.variant, "bin"), os.path.join(self.base, "bin")

    def test_a_change_that_reached_the_code_exits_0_and_says_what_differs(self):
        code, out, err = self.run_main(*self.build_with(b"new", b"old"))
        self.assertEqual((code, err), (reach.CHANGED, ""))
        self.assertIn("the change reached the compiled code: 1 of 1 objects and shader sources differ from the base's, the first of them src/CMakeFiles/llama.dir/llama.cpp.o: other code", out)

    def test_it_names_all_that_differs_and_the_shaders(self):
        """The log of the check is where a person reads what a commit changed on this card."""
        builds = self.build_with(b"new", b"old")
        self.both(SHADERS + "mul_mm.comp.cpp", source({"matmul_f32_cm2": b"\1", "matmul_f32": b"\1"}), source({"matmul_f32_cm2": b"\2", "matmul_f32": b"\1"}))
        _, out, _ = self.run_main(*builds)
        self.assertIn("2 of 2 objects and shader sources differ from the base's, the first of them src/CMakeFiles/llama.dir/llama.cpp.o: other code\n", out)
        self.assertIn("\n  %smul_mm.comp.cpp: another shader\n" % SHADERS, out)
        self.assertIn("the shaders that differ (1): matmul_f32_cm2\n", out)

    def test_a_change_that_did_not_exits_3(self):
        code, out, _ = self.run_main(*self.build_with(b"same", b"same"))
        self.assertEqual(code, reach.NOT_CHANGED)
        self.assertIn("the change did not reach the compiled code: none of 1 objects and shader sources", out)

    def test_the_base_is_never_a_change_of_itself(self):
        """On the unchanged base `{bin}` is `{base_bin}`: the check fails there, with the code that `base_exit` names, as a took-effect check must."""
        build, binaries, _ = self.build_with(b"same", b"same")
        code, out, _ = self.run_main(build, binaries, binaries)
        self.assertEqual(code, reach.NOT_CHANGED)
        self.assertIn("the variant is the base", out)

    def test_builds_that_cannot_be_compared_exit_2_and_say_why(self):
        for argv, pattern in (((self.variant, self.variant, self.base), "no object file"), (("a", "b"), "usage"), ((self.variant, "/nowhere", "/elsewhere"), "cannot compare the builds")):
            with self.subTest(argv=argv):
                code, out, err = self.run_main(*argv)
                self.assertEqual((code, out), (reach.CANNOT_COMPARE, ""))
                self.assertRegex(err, pattern)


class ShippedChecksTest(unittest.TestCase):
    def test_every_table_has_the_check_with_the_codes_that_prove_it_and_one_that_cannot_be_mistaken_for_its_failure(self):
        """The check is a took-effect check: it must fail on the base, with 3 (the tool's own 2 is no failure of the change: `base_exit`), and passes with 0."""
        for family in ("llama", "llama-next", "llama-fm", "strata", "strata-q4", "strata-nemochonk"):
            with self.subTest(family=family):
                check = next(each for each in scout.table(family)["checks"] if each["name"] == "reaches-build")
                check = checks.validate(check)
                self.assertEqual((check["took_effect"], check["base_exit"], check["gpu"]), (True, reach.NOT_CHANGED, False))
                self.assertEqual(check["argv"], ["python3", "-m", "overgear.reach", "{build}", "{bin}", "{base_bin}"])
                self.assertEqual(check["env"], {"PYTHONPATH": "{repo}"})


if __name__ == "__main__":
    unittest.main()
