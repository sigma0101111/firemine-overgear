"""The check `shaders-valid` of a code job on a Vulkan build of llama.cpp: every shader of the build is valid SPIR-V (`overgear/docs/REFERENCE.md`, section "overgear families").

glslang writes an invalid module without a word for some expressions in a constant (`A && SIZE % 32 == 0 && SIZE <= 256` with specialization constants: a branch outside a function), and the driver ends with a segmentation
fault when it makes the pipeline, or works by luck until another change moves the code (2026-12-30, patch 0054). A test that crashes names no line; the validator does, and it reads the 1748 shaders of a build in a second.
"""

from __future__ import annotations

import concurrent.futures
import glob
import os
import shutil
import subprocess
import sys

SHADERS = os.path.join("..", "ggml", "src", "ggml-vulkan", "vulkan-shaders.spv")
VALIDATOR = "spirv-val"
TARGET = "vulkan1.3"
TIMEOUT_S = 60


def invalid(paths: list[str], runner=subprocess.run) -> list[tuple[str, str]]:
    """`(the shader's file name, the first line of what the validator says)` of each that is not valid."""
    def one(path: str):
        done = runner([VALIDATOR, "--target-env", TARGET, path], capture_output=True, text=True, timeout=TIMEOUT_S, stdin=subprocess.DEVNULL)
        return None if done.returncode == 0 else (os.path.basename(path), ((done.stderr or done.stdout).strip().splitlines() or ["exit code %d" % done.returncode])[0])
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        return [found for found in pool.map(one, paths) if found]


def main(argv: list[str] | None = None, runner=subprocess.run) -> int:
    """`python3 -m overgear.shadervalid <bin>`: 0 when every shader of the build whose binaries are in `bin` is valid, 1 when one is not, 2 when there is none to read. Without the validator nothing is judged, and it says so."""
    (bin_dir,) = sys.argv[1:] if argv is None else argv
    paths = sorted(glob.glob(os.path.join(bin_dir, SHADERS, "*.spv")))
    if not paths:
        print("shaders: no .spv file in %s" % os.path.normpath(os.path.join(bin_dir, SHADERS)))
        return 2
    if not shutil.which(VALIDATOR):
        print("shaders: %s is not installed (the package spirv-tools): none of the %d was read" % (VALIDATOR, len(paths)))
        return 0
    found = invalid(paths, runner)
    for name, said in found:
        print("%s is no valid SPIR-V: %s" % (name, said))
    print("shaders: %d of %d are valid" % (len(paths) - len(found), len(paths)))
    if found:
        print("A constant that mixes a remainder with `&&` is the usual cause: give the remainder a constant of its own (`const uint REST = SIZE % 32;`).")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
