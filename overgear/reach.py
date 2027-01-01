"""`reach`: whether a change reached the compiled code, the proof that a scouted job's variant is not the base built again.

The took-effect check that the scout's tables had compared the two builds' binary directories byte by byte (`diff -rq {bin} {base_bin}`). That is true of any two builds:
every library holds the path of the directory it was built in, so a commit of a CUDA file, one that only adds a test case, and one whose code a `#if` leaves out of the HIP build
all "passed". The code of a translation unit does not hold the path: its `.text` is the same bytes wherever it was compiled, because the addresses of the strings and of the other
functions are relocations, which an object file keeps outside the section. Nor do the constants that the code reads (`.rodata`: the number of a threshold, a table), and a commit can change one of them alone; the
path is in the strings, which have sections of their own (`.rodata.str1.1`). So this compares the object files (`*.o`) of the two builds by their code sections (`.text*`,
`.data*`, `.rodata*` without the strings, and the same of the device code of a HIP object: `.hip_fatbin`), and the generated shader sources of the Vulkan backend (`*.comp.cpp`, the SPIR-V as an array, with no path in it) by
their bytes, and not their objects, which hold the same shaders. It takes effect when one object has other code or is in one of the builds only (a source that was not compiled before, or is not any more), or one shader source differs. The objects of `tests/` and of the
programs that test the engine (`<name>_parity`, `<name>_test`, `test-<name>`) are not compared: `test-backend-ops` is built by every build, and a test case is no change of the engine. Nor are the program that
writes the shader sources, which are compared themselves, and the web page of upstream's server, which every build downloads as it is that day.

It is run as a check of a scouted job (`python3 -m overgear.reach <build> <bin> <base_bin>`, `{build}`, `{bin}` and `{base_bin}` of `overgear.checks`): exit code 0 when the change
reached the compiled code, 3 when it did not (also on the base, where `{bin}` is `{base_bin}`: the check fails there, as a took-effect check must), 2 when the builds cannot be
compared (no object file in one of them, a file that is not an ELF object): that is the tool's failure and no verdict on the change, and the table's `base_exit` of 3 keeps it from
passing as one. The build of the base is `{base_bin}` with the part of `{bin}` below `{build}` taken off its end.

A change can reach the compiled code and still be one that a start never runs: upstream compiles a shader of the Vulkan backend for every way of multiplying matrices and for every type of weights, whatever the card
and the model are, and c34 and c35 (a commit for cooperative matrix 2, one for IQ3 weights) took 12 minutes of the card each, a card without the one with a model without the other. `never_runs` says so of the
shaders that `compare` names, for the runner of the batch (`overgear.batch`), which then makes no series of the job. It says it only of what is certain: a commit that would have helped and is left out costs more than
one that is measured for nothing. So one shader that may run is enough to measure, an object with other code is never judged here, and neither is a commit that names a file that makes more than shaders
(`makes_only_shaders`), whatever its build shows: a string that it changed is not seen here, and a session that ported it may have left that file out."""

from __future__ import annotations

import hashlib
import os
import re
import struct
import sys
from typing import NamedTuple

from firemine import gguf

CHANGED, NOT_CHANGED, CANNOT_COMPARE = 0, 3, 2
# The sections of an object that are its code, its initialized data and its constants. What an object keeps of its own path (the strings, the debug sections, the symbol names of a HIP object, which
# hold a hash of it) is left out: a different path is not a different change. The device code of a HIP object is one section of its own, `.hip_fatbin`, a bundle of one object file
# for each architecture (and one for the host, which is empty): of the one for the GPU the same sections are compared, the rest of it names the unit it was made from.
_CODE = re.compile(r"\.(?:text|data|rodata)(?!.*\.str\d+\.\d+$)")
_FATBIN = ".hip_fatbin"
_BUNDLE = b"__CLANG_OFFLOAD_BUNDLE__"
_NOBITS = 8
# The directories of a build whose objects are not the engine: the tests (`tests/CMakeFiles/test-backend-ops.dir/...`) and CMake's own probes.
_LEFT_OUT = ("tests", "CMakeScratch", "CompilerIdC", "CompilerIdCXX", "CompilerIdHIP")
# The CMake targets that are not the engine, so that their objects are not compared: the programs of their own that test it (`gdn_parity.dir`, `nc_unit_test.dir`, `test-backend-ops.dir`), the generator of the shader
# sources (`vulkan-shaders-gen.dir`: what it writes is compared) and the web page of llama.cpp's server (`llama-ui.dir`: the build downloads the newest one, so two builds made a day apart differ in it whatever
# their commits are: on the page alone the check passed for c44, a CUDA commit).
_NOT_THE_ENGINE = re.compile(r"(?:_parity|_test|-test)\.dir$|^test[-_].*\.dir$|^(?:vulkan-shaders-gen|llama-ui)\.dir$")
# One shader in a generated source: its name and the bytes of its SPIR-V, written as numbers. And what stands beside the shaders and says nothing more: the length of each, and the header. The rest of a source is the
# tables that say which shader is taken (`const void * add_data[2][2][2] = ...`).
_SHADER = re.compile(rb"(?:const )?unsigned char (\w+)_data\[\d*\]\s*=\s*\{([^}]*)\};?")
_WITH_A_SHADER = re.compile(rb'const uint64_t \w+_len = \d+;|#include "[^"\n]*"')
# The generated sources, by the end of their names, and the objects that are compiled from them.
_SOURCE, _ITS_OBJECT = ".comp.cpp", ".comp.cpp.o"
# The files of a commit that make shaders and nothing else of the engine: the sources of the shaders, the generator, and what no build has in the engine (tests, documents).
_SHADER_FILE = re.compile(r"\.(?:comp|glsl|md)$|(?:^|/)vulkan-shaders-gen\.cpp$|^tests/")
# The types of weights that a shader's name can hold: the quantized ones of GGUF. A plain type (F32, F16, BF16) is in the name of shaders that compute on anything, and Q8_1 is what the engine makes itself of the
# other factor of a product: neither says for which weights a shader is. Longest first, so that no name is read as a shorter one; llama.cpp writes them in small letters between the `_` of the name.
_QUANTIZED = sorted((name.lower() for name, elements, _ in gguf.GGML_TYPES.values() if elements != 1 and name != "Q8_1"), key=len, reverse=True)
_WEIGHTS_OF = re.compile("(?<![a-z0-9])(%s)(?![a-z0-9])" % "|".join(_QUANTIZED))
# What the Vulkan backend prints of a card, and the words for its matrix cores that mean a card without cooperative matrix 2. The others (`NV_coopmat2`, `NV_coopmat2v`, a word of a later llama.cpp) leave a doubt.
_CARD_LINE = re.compile(r"^ggml_vulkan: \d+ = .*\| matrix cores: (\S+)$", re.MULTILINE)
_WITHOUT_MATRIX_2 = ("none", "KHR_coopmat", "KHR_coopmat_m1")


class ReachError(ValueError):
    pass


def _sections(data: bytes, where: str) -> list[tuple[str, bytes]]:
    """(name, content) of each section of the ELF object `data` that has content (64 bits, little endian); a `ReachError` for a file that is not one."""
    if data[:4] != b"\x7fELF" or len(data) < 64 or data[4] != 2 or data[5] != 1:
        raise ReachError(f"{where} is not a 64-bit little-endian ELF object")
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    entry_size, count, names = struct.unpack_from("<HHH", data, 0x3A)
    if not shoff or entry_size < 64 or shoff + count * entry_size > len(data):
        raise ReachError(f"{where} has no readable section table")
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + number * entry_size) for number in range(count)]
    table = headers[names]
    strings = data[table[4]:table[4] + table[5]]
    return [(strings[name:strings.index(b"\0", name)].decode("ascii", "replace"), data[offset:offset + size])
            for name, kind, _, _, offset, size, *_ in headers if kind != _NOBITS]


def _device_code(bundle: bytes, where: str) -> bytes:
    """The code of the GPU objects of a HIP object's `.hip_fatbin` (a clang offload bundle: 24 bytes of magic, the number of entries, and for each its offset, size and name): the
    code sections of each entry that is an ELF object, each with its name. A bundle that is not one (a compressed one) is its own bytes: it is then as exact as the object is, which is less than it could be."""
    if not bundle.startswith(_BUNDLE):
        return bundle
    count, found, at = struct.unpack_from("<Q", bundle, 24)[0], [], 32
    for _ in range(count):
        offset, size, length = struct.unpack_from("<QQQ", bundle, at)
        name = bundle[at + 24:at + 24 + length]
        at += 24 + length
        if size and bundle[offset:offset + 4] == b"\x7fELF":
            found.append(name + b"\0" + _code(_sections(bundle[offset:offset + size], where + " (" + name.decode("ascii", "replace") + ")")))
    return b"\0".join(found)


def _code(sections: list[tuple[str, bytes]]) -> bytes:
    """The code sections of an object, each with its name and its length."""
    return b"".join(name.encode("ascii", "replace") + b"\0" + struct.pack("<Q", len(content)) + content for name, content in sections if _CODE.match(name))


def code_digest(path: str) -> str:
    """The sha256 of the code of the ELF object `path`: its code sections (`_CODE`), and those of the GPU objects in its `.hip_fatbin`; a `ReachError` for a file that is not an ELF object."""
    with open(path, "rb") as stream:
        sections = _sections(stream.read(), path)
    return hashlib.sha256(_code(sections) + b"".join(b"\0" + _device_code(content, path) for name, content in sections if name == _FATBIN)).hexdigest()


def _files(build: str, suffix: str) -> dict[str, str]:
    """The files of the build directory that end in `suffix`, by their path below it, without the directories that are not the engine."""
    found = {}
    for directory, names, files in os.walk(build):
        names[:] = [name for name in names if name not in _LEFT_OUT and not _NOT_THE_ENGINE.search(name)]
        for file in files:
            if file.endswith(suffix):
                found[os.path.relpath(os.path.join(directory, file), build)] = os.path.join(directory, file)
    return found


def _shaders(path: str | None) -> tuple[dict[str, str], bytes]:
    """The digest of each shader of the generated source `path`, by its name, and what the source has more than its shaders (`_WITH_A_SHADER`; without its spaces); nothing of a build that lacks the file."""
    if path is None:
        return {}, b""
    with open(path, "rb") as stream:
        text = stream.read()
    digests, more, end = {}, [], 0
    for found in _SHADER.finditer(text):
        digests[found.group(1).decode("ascii")] = hashlib.sha256(found.group(2)).hexdigest()
        more.append(text[end:found.start()])
        end = found.end()
    return digests, b"".join(_WITH_A_SHADER.sub(b"", b"".join([*more, text[end:]])).split())


def _same_bytes(first: str, second: str) -> bool:
    with open(first, "rb") as one, open(second, "rb") as other:
        return one.read() == other.read()


def base_build(build: str, bin_dir: str, base_bin: str) -> str:
    """The build directory of the base variant: `base_bin` less the part of `bin_dir` that is below `build` (`bin` of `<build>/bin`; nothing when the binaries are in `build`)."""
    below = os.path.relpath(os.path.realpath(bin_dir), os.path.realpath(build))
    if below == ".":
        return base_bin
    if base_bin.rstrip("/").endswith("/" + below):
        return base_bin.rstrip("/")[:-len(below) - 1]
    raise ReachError(f"the binaries of the base ({base_bin}) are not laid out as the variant's are ({bin_dir} is {below} below its build directory {build})")


class Changed(NamedTuple):
    """What one build has that the other has not (`compare`)."""
    other: list[str]  # `<path>: <how it differs>` of each object, and of each generated source that differs in more than its shaders
    sources: list[str]  # the same of each generated source that differs in its shaders alone
    shaders: list[str]  # the names of the shaders that differ, of all the sources: the ones whose SPIR-V is another, and the ones of one build only
    compared: int  # how many objects and generated sources were looked at

    @property
    def differing(self) -> list[str]:
        return self.other + self.sources


def compare(build: str, base: str) -> Changed:
    """What differs between the build directory `build` and the base's `base`: the objects with other code or with no counterpart and the generated shader sources with other bytes, with the names of the shaders that
    differ in them. A `ReachError` when either build has no object file: there is nothing to compare."""
    mine, theirs = ({path: file for path, file in _files(each, ".o").items() if not path.endswith(_ITS_OBJECT)} for each in (build, base))
    if not mine or not theirs:
        raise ReachError(f"no object file in {build if not mine else base}: the build directory is not one of a build of this machine, or its objects were cleaned away")
    other, sources, shaders = [], [], []
    for path in sorted({**mine, **theirs}):
        if path not in theirs:
            other.append(f"{path}: an object the base does not have")
        elif path not in mine:
            other.append(f"{path}: an object that only the base has")
        elif code_digest(mine[path]) != code_digest(theirs[path]):
            other.append(f"{path}: other code")
    written, before = _files(build, _SOURCE), _files(base, _SOURCE)
    for path in sorted({**written, **before}):
        if path in written and path in before and _same_bytes(written[path], before[path]):
            continue
        (new, more), (old, more_before) = _shaders(written.get(path)), _shaders(before.get(path))
        differ = [name for name in {**new, **old} if new.get(name) != old.get(name)]
        shaders += differ
        if not differ:
            other.append(f"{path}: another source with the same shaders")
        elif more != more_before:
            other.append(f"{path}: another shader, and more than its shaders")
        else:
            sources.append(f"{path}: another shader")
    return Changed(other, sources, sorted(shaders), len({**mine, **theirs}) + len({**written, **before}))


def makes_only_shaders(files: list[str]) -> bool:
    """Whether the `files` that a commit changes make shaders and nothing else of the engine (`_SHADER_FILE`). False for no file: nobody knows then what the commit changes."""
    return bool(files) and all(map(_SHADER_FILE.search, files))


def matrix_cores(text: str) -> str | None:
    """The word that the Vulkan backend prints for the matrix cores of the card in the output `text` of one of its programs, None when it names no card, or more than one and they differ."""
    found = set(_CARD_LINE.findall(text))
    return found.pop() if len(found) == 1 else None


def needs_matrix_2(shader: str) -> bool:
    """Whether the shader was compiled for cooperative matrix 2 (`matmul_f16_cm2`): the backend loads it only on a card that has it."""
    return "cm2" in shader.split("_")


def never_runs(shaders: list[str], weights, cores: str | None) -> str | None:
    """Why a start runs none of the `shaders`, as the end of a sentence that begins with what they are; None when it may run one of them. `weights` are the types that its files and its K/V cache hold, in small letters
    (`arms.weight_types`), and `cores` what the engine says of the matrix cores of the card (`matrix_cores`); either is None when it is not known, and then says nothing against a shader."""
    for_the_card, for_others, types = 0, 0, set()
    for shader in shaders:
        named = set(_WEIGHTS_OF.findall(shader))
        if needs_matrix_2(shader) and cores in _WITHOUT_MATRIX_2:
            for_the_card += 1
        elif named and weights is not None and not named & set(weights):
            for_others += 1
            types |= named
        else:
            return None
    why = []
    if for_the_card:
        why.append("%d %s cooperative matrix 2, which the card does not have (its matrix cores are %s)" % (for_the_card, "needs" if for_the_card == 1 else "need", cores))
    if for_others:
        why.append("%d %s for weights in %s, which no file of the start has" % (for_others, "is" if for_others == 1 else "are", ", ".join(sorted(types))))
    return ", and ".join(why) or None


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: python3 -m overgear.reach <build> <bin> <base_bin>", file=sys.stderr)
        return CANNOT_COMPARE
    build, bin_dir, base_bin = argv
    try:
        base = base_build(build, bin_dir, base_bin)
        if os.path.realpath(base) == os.path.realpath(build):
            print(f"the variant is the base ({build}): nothing of the compiled code differs")
            return NOT_CHANGED
        found = compare(build, base)
    except (ReachError, OSError) as error:
        print(f"cannot compare the builds: {error}", file=sys.stderr)
        return CANNOT_COMPARE
    if not found.differing:
        print(f"the change did not reach the compiled code: none of {found.compared} objects and shader sources of {build} differs from the base's ({base})")
        return NOT_CHANGED
    print(f"the change reached the compiled code: {len(found.differing)} of {found.compared} objects and shader sources differ from the base's, the first of them {found.differing[0]}")
    for line in found.differing[1:]:
        print(f"  {line}")
    if found.shaders:
        print(f"the shaders that differ ({len(found.shaders)}): {', '.join(found.shaders)}")
    return CHANGED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
