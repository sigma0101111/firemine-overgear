"""Tests of `overgear.shadervalid`: the check that every shader of a Vulkan build is valid SPIR-V. The validator is a function; no build is read."""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from overgear import shadervalid


class ShadersTest(unittest.TestCase):

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.bin = os.path.join(scratch.name, "build", "bin")
        self.shaders = os.path.join(scratch.name, "build", "ggml", "src", "ggml-vulkan", "vulkan-shaders.spv")
        os.makedirs(self.bin)
        os.makedirs(self.shaders)

    def main(self, broken: tuple = (), names: tuple = ("add.spv", "flash_attn_f32_f16_cm1.spv", "mul.spv"), validator: str | None = "/usr/bin/spirv-val") -> tuple:
        for name in names:
            with open(os.path.join(self.shaders, name), "wb"):
                pass
        asked = []

        def runner(argv, **options):
            asked.append(argv)
            bad = os.path.basename(argv[-1]) in broken
            return subprocess.CompletedProcess(argv, int(bad), "", "error: line 341: Branch must appear in a block\n  %5 = x\n" if bad else "")
        said = io.StringIO()
        with contextlib.redirect_stdout(said), mock.patch.object(shadervalid.shutil, "which", lambda name: validator):
            code = shadervalid.main([self.bin], runner)
        return code, said.getvalue(), asked

    def test_every_shader_of_the_build_is_read(self):
        code, said, asked = self.main()
        self.assertEqual((code, said), (0, "shaders: 3 of 3 are valid\n"))
        self.assertEqual(sorted(os.path.basename(argv[-1]) for argv in asked), ["add.spv", "flash_attn_f32_f16_cm1.spv", "mul.spv"])
        self.assertEqual(asked[0][:3], ["spirv-val", "--target-env", "vulkan1.3"])

    def test_one_that_is_not_valid_is_named_with_the_validators_first_line(self):
        code, said, _ = self.main(broken=("flash_attn_f32_f16_cm1.spv",))
        self.assertEqual(code, 1)
        self.assertIn("flash_attn_f32_f16_cm1.spv is no valid SPIR-V: error: line 341: Branch must appear in a block\nshaders: 2 of 3 are valid\n", said)
        self.assertIn("give the remainder a constant of its own", said)

    def test_a_build_with_no_shader_is_not_read_and_a_machine_without_the_validator_says_so(self):
        self.assertEqual(self.main(names=())[0], 2)
        code, said, asked = self.main(validator=None)
        self.assertEqual((code, asked), (0, []))
        self.assertIn("spirv-val is not installed (the package spirv-tools): none of the 3 was read", said)


if __name__ == "__main__":
    unittest.main()
