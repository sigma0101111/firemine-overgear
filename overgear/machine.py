"""`machine`: what this PC can do, measured once for a boot configuration and kept in the lab.

Every floor that overgear states is bytes over a bandwidth that was measured on this machine, or it is not stated (the design of 2026-12-19: "a floor that is a guess"). This module
measures those bandwidths and the instruction sets that decide what an engine's CPU kernels may use:

- `ram_read_gbps`: the read bandwidth of the RAM as an engine's CPU experts use it, in GB/s at 8, 12 and 16 threads (`native/membw.cpp`, built with g++: tiles of 26,112 bytes that the
  threads take from one counter, 3 GB, the median of 7 passes). A thread count is a key of the dictionary as a string (the file is JSON). `ram_gbps` gives the figure for the thread
  count of an engine, or for the nearest one measured. It is None, with the reason in `ram_note`, when the program fails;
- `vram_read_gbps` and `pcie_h2d_gbps`: what the card reads from its own memory and what it takes from pinned host memory (`native/vram.cpp`, built with hipcc). They are None, with the
  reason in `gpu_note`, when the machine has no hipcc or names no GPU. The first is the most that a kernel that only reads was seen to reach: a product of an engine that reads faster says that the figure is
  too low (the clue `machine-figure`);
- `matrix_tflops`: the rate of bf16 products on the card's matrix units, in TFLOP/s (`native/matrix.cpp`: `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` on 4096 x 4096 x 3072, with 25 MB
  operands that stay in the card's caches, the median of 7 passes). It is what a simple tiled kernel of this repository reaches when the operands are as near as a prompt chunk's are, and
  the arithmetic is all that is asked of the card: a floor for the arithmetic of a kernel, which a library's kernel may beat (the user's profile of 2026-12-19 gave the trunk's
  products, in the library's Tensile kernels, 76 TFLOP/s, and the header's flops over the recorder's time 68 to 74) and which a kernel that decodes packed weights cannot reach; it is not the peak on paper and not the rate of a product with few rows. The program checks 256
  outputs against a product in double precision before it times anything, and a product that is wrong is an error, not a rate. It is None, with the reason in `matrix_note`, for a machine
  that names no gfx11 card (the instruction is gfx11's) and for a card that the program finds without it; with no hipcc `gpu_note` says why;
- `launch_gap_us`: the median time, in microseconds, from the end of one small kernel to the begin of the next that waits for it on the same queue (`native/gap.cpp`, the kernels' own
  constant clock, the queue held by a spinning kernel while the host fills it). It is the price of a launch from the card's side and not the host's cost of one; None with `gpu_note`;
- `cpu_isa`: the names of `ISA_THAT_MATTER` that the first processor of /proc/cpuinfo lists;
- `program_hashes`: the first twelve digits of the sha256 of each program's source (`PROGRAMS`), by its file name: which programs the figures are of.

The figures belong to a boot configuration, the `key`: the kernel, the BIOS version and date, the CPU model, MemTotal and the part numbers of the memory modules (the SPD of each, which
the kernel's spd5118 and ee1004 drivers show as an `eeprom` file). A file `<lab>/machine/<sha256 of the key>.json` holds the facts of one key; `facts` reads it when it is there and
measures when it is not, and a file of another key is never used: it is named in `replaced` (and kept, as the record of that boot configuration), with `stale`'s words for what
differs. A memory speed that the BIOS sets is a BIOS setting: a BIOS update or a changed module moves the key, a changed setting inside the same version does not, and `machine --again`
measures anew.

The measuring runs inside the GPU hold (`series.hold_gpu`), on a card that holds no engine (the card's RAM and the engine's would be one measurement of both), and the RAM test takes 3 GB
and every core it is given: `facts` refuses with less than `MIN_AVAILABLE_GIB` of MemAvailable. The programs are built on demand into `<lab>/machine/bin/` under a name that holds the hash
of the source and of the compiler's command line, so that an edited program is built again and an unchanged one is not. A stored file is read only while `program_hashes` are those of the sources of now: a
program that was corrected gives another figure, and the one of before would be used for as long as the PC stays the same.

A program that fails (it does not build, exits with an error, finds its own product wrong, or prints no figure) is no reason to stop what needs none of its figures: its figures are None and its reason is
kept (`ram_note`, `matrix_note`, `gpu_note`, which names each failed program of the card), the other figures stay, and the file is written. `machine --again` measures anew after the program was mended. What
is not a program's failure (a card that holds an engine, too little RAM for the RAM test, a file that is not a machine file) stays a `MachineError`.

`scripts/overgear machine [--again]` prints the facts and the file they are in, then the stops with no shutdown that overgear has seen (`overgear.powerlog.report`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from collections.abc import Callable

from firemine import config as firemine_config, limits
from overgear import cli, fsio, gate, launcher, paths, powerlog, series
from overgear.common import now as _now, say as _say

# The directory of the lab that holds the files of the machine, and, under it, the programs.
MACHINE_DIR = "machine"
BIN_DIR = "bin"
# Where the two native programs are.
NATIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
# The instruction sets of /proc/cpuinfo that decide what an engine's CPU kernels may use: AVX2 is the floor of the kernels that every engine has; the AVX-512 sets, and AMX, are what an
# engine that was built for a narrower set leaves unused (the `cpu-isa` finding).
ISA_THAT_MATTER = ("avx2", "avx512f", "avx512_bf16", "avx512_vnni", "amx_bf16")
# The thread counts of the RAM test: below, at and above the cores of the engine's CPU share.
RAM_THREADS = (8, 12, 16)
# The RAM test takes 3 GB; it needs this much available besides, so that it does not push anything to swap or out of the cache.
MIN_AVAILABLE_GIB = 8
# A compiler or a program that does not end in this many seconds is an error.
PROGRAM_TIMEOUT_S = 300
# The ROCm directory when the configuration names none, under the root.
DEFAULT_ROCM = os.path.join("opt", "rocm")
# The part number of a module in its SPD: byte offsets and lengths for DDR5 (JEDEC 5118, memory type 0x12) and DDR4 (memory type 0x0c). The memory type is byte 2.
_SPD_PART = {0x12: (521, 30), 0x0C: (329, 20)}
_SPD_DRIVERS = ("spd5118", "ee1004")
_MEMBW_LINE = re.compile(r"^threads\s+(\d+)\s+\S+\s+\S+\s+prefetch\s+\d+:\s+median\s+([\d.]+)\s+GB/s\s+best\s+[\d.]+", re.M)
_VRAM_LINE = re.compile(r"^(vram_read|pcie_h2d):\s+median\s+([\d.]+)\s+GB/s", re.M)
_MATRIX_LINE = re.compile(r"^matrix_tflops:\s+(?:median\s+([\d.]+)\s+TFLOP/s|none\s+\((.*)\)\s*$)", re.M)
_GAP_LINE = re.compile(r"^launch_gap:\s+median\s+([\d.]+)\s+us", re.M)
# The programs of `NATIVE` that give the figures of a machine file.
PROGRAMS = ("membw.cpp", "vram.cpp", "matrix.cpp", "gap.cpp")
# The keys of a machine file, all of them: a stored file that lacks one was measured before the program that gives it was written, and is measured again (all of it).
FIELDS = ("key", "cpu_isa", "ram_read_gbps", "ram_note", "vram_read_gbps", "pcie_h2d_gbps", "gpu_note", "matrix_tflops", "matrix_note", "launch_gap_us", "program_hashes", "at", "replaced")
# The cards that have the matrix instruction that `native/matrix.cpp` uses: the names of rocm_agent_enumerator that begin with this.
MATRIX_ARCH = "gfx11"
GIB = 1 << 30


class MachineError(RuntimeError):
    pass


ERRORS = (MachineError, firemine_config.ConfigError, launcher.LauncherError, gate.GateError, series.SeriesError)


# ------------------------------------------------------------------ the boot configuration

def _text(root: str, relative: str) -> str | None:
    """The stripped text of a file under `root`, None when it cannot be read."""
    try:
        with open(os.path.join(root, relative), encoding="utf-8", errors="replace") as stream:
            return stream.read().strip()
    except OSError:
        return None


def _required(root: str, relative: str) -> str:
    found = _text(root, relative)
    if not found:
        raise MachineError("cannot read %s: the machine cannot be told from another without it" % os.path.join(root, relative))
    return found


def _cpuinfo_first(root: str) -> list[str]:
    """The lines of the first processor of /proc/cpuinfo (up to the first blank line)."""
    lines: list[str] = []
    for line in _required(root, "proc/cpuinfo").splitlines():
        if not line.strip() and lines:
            break
        lines.append(line)
    return lines


def _cpu_model(root: str) -> str:
    for line in _cpuinfo_first(root):
        key, _, value = line.partition(":")
        if key.strip() == "model name":
            return value.strip()
    raise MachineError("%s has no `model name` line: the CPU cannot be named" % os.path.join(root, "proc/cpuinfo"))


def cpu_isa(root: str = "/") -> list[str]:
    """The names of `ISA_THAT_MATTER` among the flags of the first processor of /proc/cpuinfo, sorted. Whole words: `amx_bf16_x` is not `amx_bf16`."""
    for line in _cpuinfo_first(root):
        key, _, value = line.partition(":")
        if key.strip() == "flags":
            return sorted(set(value.split()) & set(ISA_THAT_MATTER))
    return []


def _mem_total_kib(root: str) -> int:
    for line in _required(root, "proc/meminfo").splitlines():
        found = re.match(r"MemTotal:\s+(\d+)\s*kB", line)
        if found:
            return int(found.group(1))
    raise MachineError("%s has no MemTotal line" % os.path.join(root, "proc/meminfo"))


def _spd_parts(root: str) -> list[str]:
    """The part numbers of the memory modules, one for each module, sorted: the SPD `eeprom` of every I2C device that the spd5118 or the ee1004 driver serves, read at the place that
    its memory type says (DDR5 or DDR4). A device of another driver, a file that is too short and a module with no part number are left out; a machine whose kernel shows no SPD has none."""
    base = os.path.join(root, "sys", "bus", "i2c", "devices")
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return []
    parts = []
    for name in names:
        if _text(base, os.path.join(name, "name")) not in _SPD_DRIVERS:
            continue
        try:
            with open(os.path.join(base, name, "eeprom"), "rb") as stream:
                data = stream.read()
        except OSError:
            continue
        place = _SPD_PART.get(data[2]) if len(data) > 2 else None
        if place is None or len(data) < place[0] + place[1]:
            continue
        part = data[place[0]:place[0] + place[1]].decode("ascii", errors="replace").replace("\0", " ").strip()
        if part:
            parts.append(part)
    return sorted(parts)


def read_key(root: str = "/") -> dict:
    """The key of this boot configuration: `kernel`, `bios_version` and `bios_date` (None when the machine has no DMI), `cpu_model`, `mem_total_kib` and `spd_part` (the list of the
    modules' part numbers, empty when none can be read). MachineError when the kernel, the CPU or MemTotal cannot be read: such a machine cannot be told from another."""
    return {"kernel": _required(root, "proc/sys/kernel/osrelease"), "bios_version": _text(root, "sys/class/dmi/id/bios_version"),
            "bios_date": _text(root, "sys/class/dmi/id/bios_date"), "cpu_model": _cpu_model(root), "mem_total_kib": _mem_total_kib(root), "spd_part": _spd_parts(root)}


def key_sha(key: dict) -> str:
    """The sha256 of a key, which names its file: the key as JSON with sorted keys and no spaces."""
    return hashlib.sha256(json.dumps(key, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# What each field of the key is called in a sentence of `stale`, and whether the name is a plural (`were`, `are`).
_KEY_WORDS = {"kernel": ("the kernel", False), "bios_version": ("the BIOS version", False), "bios_date": ("the BIOS date", False), "cpu_model": ("the CPU", False),
              "mem_total_kib": ("MemTotal", False), "spd_part": ("the memory modules", True)}


def _said(field: str, value) -> str:
    return "%s KiB" % value if field == "mem_total_kib" else str(value)


def stale(found: dict, root: str = "/") -> str | None:
    """None when `found` (the facts of a machine file) were measured on this boot configuration; else one sentence that names the file's measuring time and every field of the key that
    is not what it was, with the old value and the new. Facts with no key are stale too."""
    old = found.get("key") if isinstance(found, dict) else None
    if not isinstance(old, dict):
        return "the facts have no key: they cannot be told from another machine's"
    new = read_key(root)
    differences = []
    for field in new:
        if old.get(field) != new[field]:
            noun, plural = _KEY_WORDS[field]
            differences.append("%s %s %s and %s %s" % (noun, "were" if plural else "was", _said(field, old.get(field)), "are" if plural else "is", _said(field, new[field])))
    if not differences:
        return None
    return "measured at %s on another boot configuration: %s" % (found.get("at"), "; ".join(differences))


# ------------------------------------------------------------------ the programs

def _run(argv: list[str], env: dict | None = None, timeout: float | None = None) -> tuple[int, str]:
    """Run `argv` with no input: (its exit code, its standard output and error as one text). MachineError for a program that cannot be started or does not end in `timeout` seconds."""
    try:
        done = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env, timeout=timeout or PROGRAM_TIMEOUT_S)
    except OSError as error:
        raise MachineError("cannot run %s: %s" % (argv[0], error.strerror or error)) from None
    except subprocess.TimeoutExpired:
        raise MachineError("%s did not end in %g s" % (os.path.basename(argv[0]), timeout or PROGRAM_TIMEOUT_S)) from None
    return done.returncode, done.stdout


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "no output"


def _checked(argv: list[str], what: str, env: dict | None = None) -> str:
    """The output of `argv`, MachineError with its last line when it exits with another code than 0."""
    code, text = _run(argv, env)
    if code != 0:
        raise MachineError("%s failed (exit code %d): %s" % (what, code, _last_line(text)))
    return text


def hipcc_environment(rocm: str) -> dict:
    """The environment that the hipcc of `rocm` is run in: this process's, with `ROCM_PATH`. hipcc finds the headers of ROCm only with it, and a job that systemd started has none."""
    return {**os.environ, "ROCM_PATH": rocm}


def _source(source: str) -> bytes:
    """The text of the program `source` of `NATIVE`. MachineError when it cannot be read."""
    path = os.path.join(NATIVE, source)
    try:
        with open(path, "rb") as stream:
            return stream.read()
    except OSError as error:
        raise MachineError("cannot read %s: %s" % (path, error.strerror or error)) from None


def program_hashes() -> dict:
    """`{program of PROGRAMS: the first twelve digits of the sha256 of its source}`, as the sources are now."""
    return {source: hashlib.sha256(_source(source)).hexdigest()[:12] for source in PROGRAMS}


def _program(source: str, compiler: list[str], directory: str, note: Callable[[str], None], env: dict | None = None, after: tuple = ()) -> str:
    """The path of the program built from `native/<source>` with the command line `compiler` (the compiler and its flags) in `<directory>`, built only when no program of this source
    and this command line is there: its name holds the hash of both. `env` is the compiler's environment, this process's when None, and `after` the words that follow the source (the libraries). MachineError, with the
    compiler's last line, when the build fails."""
    path, code, stem = os.path.join(NATIVE, source), _source(source), source.rsplit(".", 1)[0]
    built = os.path.join(directory, "%s-%s" % (stem, hashlib.sha256(code + "\0".join([*compiler, *after]).encode("utf-8")).hexdigest()[:12]))
    if os.path.exists(built):
        return built
    os.makedirs(directory, exist_ok=True)
    note("building %s with %s" % (source, os.path.basename(compiler[0])))
    temporary = built + ".tmp"
    try:
        _checked([*compiler, path, *after, "-o", temporary], os.path.basename(compiler[0]) + " on " + source, env)
        os.replace(temporary, built)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return built


def parse_membw(text: str) -> dict:
    """{thread count as a string: median GB/s} of the lines `membw` prints (`threads 12 tile thp prefetch    0: median 74.4 GB/s best 74.9`). MachineError, quoting the last
    line of the text, when it has none."""
    found = {number: float(median) for number, median in _MEMBW_LINE.findall(text)}
    if not found:
        raise MachineError("membw printed no figure: %s" % _last_line(text))
    return found


def parse_vram(text: str) -> tuple[float, float]:
    """(`vram_read`, `pcie_h2d`) in GB/s from the lines `vram` prints. MachineError, naming the one that is missing and quoting the last line, when a figure is not there."""
    found = {name: float(median) for name, median in _VRAM_LINE.findall(text)}
    for name in ("vram_read", "pcie_h2d"):
        if name not in found:
            raise MachineError("vram printed no %s figure: %s" % (name, _last_line(text)))
    return found["vram_read"], found["pcie_h2d"]


def parse_matrix(text: str) -> tuple:
    """(`matrix_tflops`, the reason it is None or None) from the line `matrix` prints: its median in TFLOP/s, or `none (<reason>)` for a card without the instruction. MachineError, quoting
    the last line of the text, when it has neither."""
    found = _MATRIX_LINE.search(text)
    if not found:
        raise MachineError("matrix printed no matrix_tflops line: %s" % _last_line(text))
    return (float(found.group(1)), None) if found.group(1) is not None else (None, found.group(2))


def parse_gap(text: str) -> float:
    """`launch_gap_us` from the line `gap` prints (its median, in microseconds). MachineError, quoting the last line of the text, when it has none."""
    found = _GAP_LINE.search(text)
    if not found:
        raise MachineError("gap printed no launch_gap line: %s" % _last_line(text))
    return float(found.group(1))


def ram_gbps(found: dict, threads: int) -> float | None:
    """The RAM read bandwidth of `found` (the facts) for an engine with `threads` threads: the figure measured at that count, else the one of the nearest count measured (a tie goes to
    the lower count). None when the facts hold no RAM figure."""
    measured = found.get("ram_read_gbps")
    if not measured:
        return None
    nearest = min(measured, key=lambda count: (abs(int(count) - threads), int(count)))
    return measured[nearest]


def _hip_figures(rocm: str, directory: str, note: Callable[[str], None]) -> dict:
    """The figures of the card's programs, `{"vram_read_gbps", "pcie_h2d_gbps", "matrix_tflops", "matrix_note", "launch_gap_us", "gpu_note"}`, each from a program of `native/` built with
    `<rocm>/bin/hipcc` for every GPU that `rocm_agent_enumerator` names (the placeholder `gfx000` is not one; `matrix.cpp` only for the gfx11 ones, the only cards that have its instruction).
    The programs see the first GPU unless HIP_VISIBLE_DEVICES says another, as the engines do. Without a hipcc, or when no GPU is named, every figure is None and `gpu_note` says why; a machine
    with no gfx11 card has no matrix figure and `matrix_note` says why, and the card's other figures are there. A program that fails (its build, its exit code, a product that its own check finds
    wrong, a line it does not print) gives None for its figures and its reason in `matrix_note` (the matrix program) or `gpu_note` (the others, each reason after the one before): the other figures stay,
    and so does `improve` on an engine that needs none of the failed ones (review 8, finding 16)."""
    figures: dict = {"vram_read_gbps": None, "pcie_h2d_gbps": None, "matrix_tflops": None, "matrix_note": None, "launch_gap_us": None, "gpu_note": None}
    hipcc = os.path.join(rocm, "bin", "hipcc")
    if not os.path.exists(hipcc):
        figures["gpu_note"] = "no hipcc at %s: the card's read speed, the PCIe link, the matrix units' rate and the launch gap were not measured" % hipcc
        return figures
    code, text = _run([os.path.join(rocm, "bin", "rocm_agent_enumerator")])
    archs = [line.strip() for line in text.splitlines() if code == 0 and line.strip().startswith("gfx") and line.strip() != "gfx000"]
    if not archs:
        figures["gpu_note"] = "rocm_agent_enumerator names no GPU (%s): the card's read speed, the PCIe link, the matrix units' rate and the launch gap were not measured" % _last_line(text)
        return figures
    environment = {**os.environ, "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES", "0")}
    binaries = os.path.join(directory, BIN_DIR)
    failed: list = []

    def measure(source: str, wanted: list, doing: str, parse: Callable[[str], object], name: str, key: str):
        """`parse` of the output of the program built from `native/<source>` for `wanted` and run, None when it fails: its reason goes to `failed` (the `gpu_note`) or to `figures[key]`."""
        try:
            program = _program(source, [hipcc, "-O3", *("--offload-arch=" + arch for arch in wanted)], binaries, note, hipcc_environment(rocm))
            note(doing)
            return parse(_checked([program], name, environment))
        except MachineError as error:
            note("%s: the figure is not stated: %s" % (name, error))
            if key == "gpu_note":
                failed.append(str(error))
            else:
                figures[key] = str(error)
            return None

    found = measure("vram.cpp", archs, "measuring the card's memory and the PCIe link (2 GiB read, 1 GiB copied, 7 passes each)", parse_vram, "vram", "gpu_note")
    figures["vram_read_gbps"], figures["pcie_h2d_gbps"] = found if found is not None else (None, None)
    capable = [arch for arch in archs if arch.startswith(MATRIX_ARCH)]
    if capable:
        found = measure("matrix.cpp", capable, "measuring the matrix units (bf16 products of 4096 x 4096 x 3072, 7 passes of 10)", parse_matrix, "matrix", "matrix_note")
        if found is not None:
            figures["matrix_tflops"], figures["matrix_note"] = found
    else:
        figures["matrix_note"] = "the machine names no %s card (%s): the matrix units' rate needs the instruction wmma_f32_16x16x16_bf16, which only those have" % (MATRIX_ARCH, ", ".join(archs))
    figures["launch_gap_us"] = measure("gap.cpp", archs, "measuring the launch gap (2000 dependent kernels, 5 passes)", parse_gap, "gap", "gpu_note")
    figures["gpu_note"] = "; ".join(failed) or None
    return figures


# ------------------------------------------------------------------ the facts

def _load(path: str, key: dict) -> dict:
    """The facts of the machine file `path`, which must be the file of `key`: MachineError when it cannot be read or is not a machine file."""
    try:
        with open(path, encoding="utf-8") as stream:
            found = json.load(stream)
    except (OSError, ValueError) as error:
        raise MachineError("%s is not a machine file (%s): `scripts/overgear machine --again` measures and writes it anew" % (path, error)) from None
    if not isinstance(found, dict) or found.get("key") != key:
        raise MachineError("%s is not a machine file of this boot configuration: `scripts/overgear machine --again` measures and writes it anew" % path)
    return found


def _not_of_now(found: dict, programs: dict) -> str | None:
    """Why the facts of a stored file of this boot configuration are not used, None when they are: it lacks a key of `FIELDS`, or a program is not the one that gave its figures (`programs`: `program_hashes`)."""
    absent = [name for name in FIELDS if name not in found]
    if absent:
        return "the file has no %s (it was measured before they were)" % ", ".join(absent)
    changed = [source for source, digits in programs.items() if found["program_hashes"].get(source) != digits]
    return "%s %s changed since the file was measured" % (", ".join(changed), "has" if len(changed) == 1 else "have") if changed else None


def _newest_other(directory: str, own: str, root: str) -> dict | None:
    """The newest machine file of `directory` other than `own` that can be read, as `{"file", "at", "why"}` (`why` is `stale`'s sentence for it), None for none: the newest by the time it
    says it was measured, and by the time of its last change when two say the same second. A file that cannot be read is not a machine file of any key, and is left out."""
    try:
        names = [name for name in os.listdir(directory) if name.endswith(".json") and os.path.join(directory, name) != own]
    except OSError:
        return None
    found = []
    for name in names:
        try:
            with open(os.path.join(directory, name), encoding="utf-8") as stream:
                facts = json.load(stream)
        except (OSError, ValueError):
            continue
        if isinstance(facts, dict) and isinstance(facts.get("key"), dict) and isinstance(facts.get("at"), str):
            found.append((facts["at"], os.stat(os.path.join(directory, name)).st_mtime_ns, name, facts))
    if not found:
        return None
    at, _, name, facts = max(found, key=lambda item: item[:2])
    return {"file": os.path.join(directory, name), "at": at, "why": stale(facts, root)}


def _check_free(root: str, note: Callable[[str], None], least: float = MIN_AVAILABLE_GIB, takes: str = "the RAM test takes 3 GB") -> None:
    """MachineError unless the card holds no engine (`series.wait_for_card`: it waits a moment for an engine that has just stopped) and `least` GiB of RAM are available for the program (`takes` says which)."""
    try:
        series.wait_for_card(root, note)
    except series.SeriesError as error:
        raise MachineError("the machine is measured on a free card: %s" % error) from None
    available = gate.meminfo(root)["mem_available"]
    if available < least * GIB:
        raise MachineError("%s and needs at least %d GiB of RAM available: %.1f GiB are. Stop what holds the memory and run it again" % (takes, least, available / GIB))


def _measure(found: dict, root: str, config: dict | None, directory: str, note: Callable[[str], None]) -> None:
    """Fill the figures of `found` (inside the GPU hold): the RAM at each of `RAM_THREADS`, then the card's memory, the PCIe link, the matrix units and the launch gap. A program that fails gives
    None and its reason (`ram_note` for the RAM test, `_hip_figures` for the card's), and the other figures stay; what is not the program's fault (a card that holds an engine, too little RAM
    for the test) is a `MachineError`."""
    _check_free(root, note)
    try:
        program = _program("membw.cpp", ["g++", "-O3", "-march=native", "-std=c++17", "-pthread"], os.path.join(directory, BIN_DIR), note)
        note("measuring the RAM's read bandwidth at %s threads (3 GB, the median of 7 passes)" % ", ".join(map(str, RAM_THREADS)))
        measured = parse_membw(_checked([program, *map(str, RAM_THREADS)], "membw"))
        missing = [count for count in RAM_THREADS if str(count) not in measured]
        if missing:
            raise MachineError("membw printed no figure for %s threads: %s" % (", ".join(map(str, missing)), ", ".join("%s: %s GB/s" % item for item in measured.items())))
        found["ram_read_gbps"], found["ram_note"] = {str(count): measured[str(count)] for count in RAM_THREADS}, None
    except MachineError as error:
        note("membw: the figure is not stated: %s" % error)
        found["ram_read_gbps"], found["ram_note"] = None, str(error)
    rocm = (config or {}).get("rocm_path") or os.path.join(root, DEFAULT_ROCM)
    found.update(_hip_figures(rocm, directory, note))


def facts(root: str = "/", measure: bool = True, *, config: dict | None = None, lab: str | None = None, again: bool = False, held: bool = False,
          note: Callable[[str], None] = print) -> dict:
    """The facts of this machine, the keys of `FIELDS`: `key`, `cpu_isa`, `ram_read_gbps` ({threads: median GB/s}), `vram_read_gbps`, `pcie_h2d_gbps`, `gpu_note` (why the card's figures are
    None, or None), `matrix_tflops` (None, with `matrix_note` for the reason, on a machine with no gfx11 card), `launch_gap_us`, `program_hashes`, `at` (when they were measured) and `replaced` (None, or
    `{"file", "at", "why"}` of the machine file that these facts stand in the place of: the newest file of another key, named with `stale`'s words, the same file when `again` measured it anew, or the same
    file when its figures are not of the programs of now, with `_not_of_now`'s words).

    The file of this key in `<lab>/machine/` is read when it is there, has every key of `FIELDS`, is of the programs of now and `again` is false: nothing is measured then. Otherwise, with `measure`, the figures
    are measured inside the GPU hold (`series.hold_gpu(config, ...)`, which needs `config`, the launcher's configuration; with `held` the caller holds the GPU already and no second hold is taken,
    which would wait for the first for ever) and the file is written whole: one program that is new or that changed has all of it measured again. With no
    `measure` and no file, or one that is not of the programs of now (`replaced` says why: a file is never edited), the figures and `at` are None and nothing is written: the facts that can be read without the
    programs. `lab` is the lab directory (`paths.lab_root()`), `root` the root of the sysfs and procfs. MachineError for a file that is not a machine file, for a card that holds an
    engine, for RAM that is short, and for a program that fails."""
    key, programs = read_key(root), program_hashes()
    directory = os.path.join(lab or paths.lab_root(), MACHINE_DIR)
    path = os.path.join(directory, key_sha(key) + ".json")
    replaced = None
    if os.path.exists(path):
        if again:
            try:
                earlier = _load(path, key)
            except MachineError:
                earlier = {}
            replaced = {"file": path, "at": earlier.get("at"), "why": "measured again on request (--again)"}
        else:
            earlier = _load(path, key)
            why = _not_of_now(earlier, programs)
            if why is None:
                return earlier
            replaced = {"file": path, "at": earlier.get("at"), "why": why + ": measured again, all of it"}
            note("the machine file %s is not used: %s" % (path, why))
    else:
        replaced = _newest_other(directory, path, root)
    if replaced is not None and replaced["file"] != path:
        note("the machine file %s is of another boot configuration and is not used: %s" % (replaced["file"], replaced["why"]))
    found = {"key": key, "cpu_isa": cpu_isa(root), "ram_read_gbps": None, "ram_note": None, "vram_read_gbps": None, "pcie_h2d_gbps": None, "gpu_note": None, "matrix_tflops": None, "matrix_note": None,
             "launch_gap_us": None, "program_hashes": programs, "at": None, "replaced": replaced}
    if not measure:
        return found
    if held:
        _measure(found, root, config, directory, note)
    elif config is None:
        raise MachineError("the figures are measured inside the GPU hold: give the launcher's configuration, or `held` when the caller holds the GPU")
    else:
        with series.hold_gpu(config, "overgear machine", note):
            _measure(found, root, config, directory, note)
    found["at"] = _now()
    os.makedirs(directory, exist_ok=True)
    fsio.write_json(path, found)
    return found


# ------------------------------------------------------------------ the command

def describe(found: dict, path: str) -> list[str]:
    """The lines the command prints for the facts of the machine file `path`."""
    key = found["key"]
    lines = ["machine %s: kernel %s, BIOS %s (%s), %s, %.1f GiB of RAM, modules %s" % (
        key_sha(key)[:12], key["kernel"], key["bios_version"], key["bios_date"], key["cpu_model"], key["mem_total_kib"] / (1 << 20), ", ".join(key["spd_part"]) or "not readable"),
        "CPU sets that matter: %s" % (", ".join(found["cpu_isa"]) or "none")]
    if found["at"] is None:
        lines.append("not measured: the file %s does not exist" % path)
    else:
        lines.append("measured %s" % found["at"])
        lines.append("RAM read: " + (", ".join("%s threads %.1f GB/s" % (count, speed) for count, speed in found["ram_read_gbps"].items()) if found["ram_read_gbps"] else "not measured"))
        lines.append("VRAM read: %s" % ("%.1f GB/s" % found["vram_read_gbps"] if found["vram_read_gbps"] is not None else "not measured"))
        lines.append("PCIe host to card: %s" % ("%.1f GB/s" % found["pcie_h2d_gbps"] if found["pcie_h2d_gbps"] is not None else "not measured"))
        lines.append("bf16 products on the matrix units: %s" % ("%.1f TFLOP/s" % found["matrix_tflops"] if found["matrix_tflops"] is not None else "not measured"))
        lines.append("Launch gap between dependent kernels: %s" % ("%.2f us" % found["launch_gap_us"] if found["launch_gap_us"] is not None else "not measured"))
        for reason in (found["ram_note"], found["gpu_note"], found["matrix_note"]):
            if reason:
                lines.append("note: " + reason)
    replaced = found.get("replaced")
    if replaced:
        lines.append("replaces %s (measured %s): %s" % (replaced["file"], replaced["at"], replaced["why"]))
    lines.append("file: " + path)
    return lines


def _limits_line(root: str) -> str:
    """What `machine` says of the clock limits against the power-offs (`firemine.limits`): those that are installed and in force, or the user's sentence for one that is missing."""
    lacking = limits.sentence(root)
    if lacking:
        return lacking
    if limits.missing(root) is None:
        return "clock limits: what is in force cannot be read now"
    now = limits.in_force(root)
    held = {name: limit for name, limit in limits.installed(root).items() if now.get(name) is not None and now[name] <= limit}  # all of them, but on a machine without the card
    if not held:
        return "clock limits: none for this machine"
    words = ["%s %d MHz" % (part, held[name]) for name, part in (("clock", "card"), ("cpu", "processor")) if name in held]
    return "clock limits: %s, %s" % (", ".join(words), "both in force" if len(words) == 2 else "in force")


def _cmd_machine(args) -> int:
    config = firemine_config.load()
    found = facts(args.root, True, config=config, again=args.again, note=_say)
    path = os.path.join(paths.lab_root(), MACHINE_DIR, key_sha(found["key"]) + ".json")
    for line in describe(found, path):
        print(line)
    print(_limits_line(args.root))
    for line in powerlog.report(paths.lab_root(), root=args.root):  # what this PC did to the steps that ran on it: the stops with no shutdown
        print(line)
    return 0


def register(subparsers) -> None:
    command = cli.add_command(subparsers, "machine", "what this PC can do: the RAM's read bandwidth, the card's, the PCIe link, the matrix units' rate, the launch gap and the CPU's instruction sets, measured once for a boot configuration",
                              cli.guarded(_cmd_machine, ERRORS))
    command.add_argument("--again", action="store_true", help="measure anew even when the file of this boot configuration is there, and replace it")
    command.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests
