"""strata-q4 adapter: upstream Strata v0.2.31 built for Qwen4-35B-A3B (`-DSTRATA_GEOMETRY=q4_lite`), driven by upstream's Python server.

scripts/build-strata-q4.sh builds github.com/Niko1221/Strata at its own pin into ~/.cache/firemine/strata-q4 (the checkout) and
build-strata-q4/ (`strata`), with its own venv and the patch of scripts/strata-q4-patches (the PLE table in anonymous RAM):
a separate checkout from `strata`'s and `strata-inkling`'s (v0.2.23 with firemine's patches, which do not apply to v0.2.31). The engine runs Qwen4-35B-A3B GGUFs (`general.architecture =
qwen4exp`, `block_count` 41 = 40 trunk layers + the MTP block `blk.40`, 256 experts top-8, hidden 2048: the geometry the binary
is compiled for) after scripts/strata-q4-prep.sh has made, beside the model, the files it reads (firemine/strata_q4_prep.py):

    <model dir>/strata/trunk40.gguf                 the trunk as a GGUF of its own (tools/qwen4_split_gguf.py): `--native` and `--native-dense-gguf`
    <model dir>/strata/pack/                        the pack of its dense weights (tools/iq_pack.py --compat-bf16): `--pack`
    <model dir>/strata/pack-resident/               links to every file of pack/ but the engine-written experts.bin: `--pack` of the resident mode
    <model dir>/strata/rt/                          the MTP layer, made from Qwen's pinned weights (tools/mtp_fetch.py, mtp_pack.py, mtp_rt.py) and
                                                    its draft vocabulary: `--mtp`
    <model dir>/strata/expert-profile-40x256.bin    the neutral expert profile (tools/qwen4_neutral_profile.py): `--expert-profile`
    <model dir>/strata/dflash2.pack                 the DFlash2 drafter (tools/dflash2_pack.py), made when a checkpoint of one is found

and the per-layer embedding table stays where it is, in the shard of the original files that holds it (`--ple-gguf`: not shard 1, which
holds none, for a two-shard file). The server is started the way strata's is

    <python> <root>/terminal/serve/server.py --engine strata --config <state>/run/strata-q4-<id>.json
        --port P --host 127.0.0.1 --no-api-key --offline          (cwd = <root>)

with a run config of exe, args, cwd, tokenizer (the pack's), model_name (the registry id), host, gpu, backend `hip`, env and log
(the engine's own log: the speed reading of the Control Center reads it) and `arch: qwen4exp_q4_lite`, which makes the server treat the
file as Qwen4-35B-A3B's (the binary is not named `strata-q4-lite`, serve/qwen4_kind.py). Readiness is upstream's, as for strata: GET
/health says {"service": "strata", "loaded": true}.

Two things differ by the row the matrix made for the start (firemine/matrix.py `evaluate_strata_q4`), as options of this adapter:

* `resident_experts`: a model whose experts do not all fit in the VRAM cache (UD-Q8_K_XL: 4.7 to 5k of 10240) runs in the resident RAM
  mode, `--resident-experts --ple-io ram --adapt-async 1 --conversation-cache-mib N --adapt-swaps 24` with `STRATA_PLE_ANON_RAM=1`: the experts the GPU
  cache does not hold are held once, page-locked, in RAM (not also in a 31.88 GiB arena), the PLE table is read into anonymous RAM
  (it was reclaimable page cache: 3.4 ms of every window on the Q8), the adaptive tier runs between windows and swaps at most 24 experts a
  round (ADAPT_SWAPS), and the conversation cache
  has the size the matrix counted (the engine would size it from MemAvailable). The mode reads the experts from `trunk40.gguf` in place and
  refuses a pack directory that holds an `experts.bin` written by an engine started with STRATA_ARENA_MMAP=1 (one blob longer than the
  layout it expects: its size check is exact), so `--pack` is `pack-resident/`; the page cache of the model's files is dropped
  before the start and the engine's own again at the guard samples whose MemFree is under `supervisor.DROP_BELOW_FREE_MIB` while it is `starting` (`LaunchSpec.drop_cache`); and the supervisor watches MemAvailable and the swap while the engine is `starting` and stops it
  on a burst (`LaunchSpec.memory_guard`, `GUARD_*` below). Two of eight lab starts burst into swap (+2.6 and +4.2 GiB in seconds) without the
  drop and none of the two that followed it did, but a start of the verification harness with a cold cache burst (+7.7 GiB, one of its 15), so
  the drop is no cure and the cause is not known: the guard is what protects the machine. A model whose experts all fit keeps `--ple-io mmap`
  and the rest of the start it was measured with.
* `drafter`: `mtp` (the default: the MTP layer, `--mtp rt --spec 4 --spec-min-p 0.5`) or `dflash2` (the DFlash2 drafter alone, for code:
  the run config's `drafting`/`dflash2` keys make the server add `--draft dflash2 --draft-model <dflash2.pack> --draft-fallback none
  --draft-tap block-input --draft-conf 0.5`; `--spec 8` and `STRATA_DF2_HEAD=native`). One
  start serves one drafter: `--draft auto` (both, a request names one) was measured 6 to 8 % slower on code than the separate engines and
  needs a per-request choice the launcher cannot make without guessing, so it is not used (docs/multi-engine.md, strata-q4).
"""
from __future__ import annotations

import json
import os

from .. import classify, dflash2
from .base import LOOPBACK, EngineAdapter, LaunchSpec, MemoryGuard, executable, get_json

ARCH = "qwen4exp_q4_lite"  # the run config's "arch": the server routes by it (serve/qwen4_kind.py)
DRAFTERS = ("mtp", dflash2.DFLASH2)  # of `base.DRAFTERS`: this engine has no DSpark drafter
KV_TYPES = ("int8", "k8v4", "q4_0", "fp16")  # generate.cpp --kv; the bytes of each are in matrix.STRATA_KV_CELL_BYTES
# the shape the binary is compiled for (engine/include/strata/core/geometries/q4_lite.hpp), against the descriptor's params
GEOMETRY = {"trunk_layers": 40, "nextn_predict_layers": 1, "hidden_size": 2048, "num_attention_heads": 16,
            "num_key_value_heads": 2, "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512}
# ggml types the compiled expert kernels take as gate/up and as down (`strata --expert-support GU,D,2048,512`: exit 0 or 3, asked of the
# v0.2.26 binary built for gfx1100 on 2026-12-04, one type against Q4_K). Gate and up must be one type (tools/iq_pack.py)
EXPERT_GATE_UP = {"Q4_0", "Q4_1", "Q5_0", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ4_NL",
                  "IQ3_S", "IQ2_S", "IQ4_XS", "IQ1_M", "Q2_0"}
EXPERT_DOWN = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ3_XXS", "IQ4_NL", "IQ3_S", "IQ4_XS",
               "Q2_0"}
# GPU_PINNED_MIN_XFER_SIZE (MiB) and STRATA_ENGINE_NICE=0 as for `strata` (strata.py ENV): ROCclr stages the copies from pageable memory
# instead of locking them, and the engine is not niced on a machine with an integrated GPU. The other variables of `strata`'s ENV
# (STRATA_PREFILL_CPU_SHARE, STRATA_HC_UPMIX), its route prior and its hipBLASLt table were measured on Flash-Next only: not set here.
# STRATA_ROUTE_WIN=1: the verify window's router in one launch pair per layer instead of a pair per token (upstream's opt-in on every card
# but gfx906; the q4_lite router, 256 x 8, is past the native one's 512 x 10, so this card took the per-token loop). Found by overgear's
# research night of 2026-12-14 (batch b6, family hip-fewer-launches): kernels per layer of a verify round 46.2 -> 40.2, output tokens and
# teacher-forced distributions identical to the base (KL20 0, top-1 100 %), upstream's route_window_parity and router_top10_parity pass;
# A-B-B-A with MTP at 1,048,576 tokens, the launcher's build with and without it: Italian (u2) +4.5 %, code (u5) +2.5 %, the brain's own
# requests (cc) +6.3 % (docs/amd-rdna3.md)
ENV = {"GPU_PINNED_MIN_XFER_SIZE": "1048576", "STRATA_ENGINE_NICE": "0", "STRATA_ROUTE_WIN": "1"}
# the resident mode reads the PLE table (20.3 GiB in the Q8_0 shard 2) into anonymous RAM (patch 0005, upstream PR 7986), 8 parallel preads at
# 0.48 GiB/s; the table of a model whose experts all fit is read through the OS file cache, mapped ("direct" read it at 16 MB/s of random reads
# from this machine's SATA disk, docs/multi-engine.md, strata-q4)
PLE_IO = "mmap"
PLE_IO_RESIDENT = "ram"
RESIDENT_ENV = {"STRATA_PLE_ANON_RAM": "1"}
ADAPT_ASYNC = "1"  # --adapt-async: the adaptive tier advances between windows; the blocking tier would run a swap's memcpy on the main thread
PREFILL = "4096"  # --prefill: the prompt chunk of the measured runs (the matrix's `prefill` says the same)
SPEC_MIN = 2  # --spec: a native pack is refused below 2 (generate.cpp)
SPEC_MIN_P = "0.5"  # the MTP drafter's --spec-min-p
# the DFlash2 drafter's start (strata-df2/DF2.md D0): draft confidence 0.5, the taps of the block's input, the target's whole head
# (STRATA_DF2_HEAD=native: no pruned vocabulary)
DFLASH2_FAMILY = "qwen4"
DFLASH2_TAP = "block-input"
DFLASH2_CONF = "0.5"
DFLASH2_ENV = {"STRATA_DF2_HEAD": "native"}
# --adapt-swaps in the resident mode, either drafter: at most 24 expert swaps per adaptive round cut the GPU wait the swaps cost (every swap
# copies the evicted expert back to RAM). overgear's campaign qwen4-q8-1m (2026-12-08, A-B-B-A, 1,048,576 tokens): with MTP, 24 against the
# engine's 96 gave code (u5) +7.0 % and no difference on Italian (u2) or the editor (w4); with DFlash2, 24 against the 48 used until then gave
# the editor's code (w5) +6.4 % and no difference on u5 or w4 (the lab's 48 had gained 4 to 6 % on code over 96, speed/STEP2.md R48)
ADAPT_SWAPS = 24

# the resident start's memory guard (supervisor, while `starting`): the lab's own guard stopped an engine under 3 GiB of MemAvailable or when the
# swap in use grew by 2 GiB, and the engine's memory guard floors at 2560 MiB. The healthy starts grew the swap by 0 to 315 MiB (launcher, 524288 and
# 1,048,576 tokens, 2026-12-05) and left MemAvailable at 4995 MiB or more; the bursts grew it by 2.6 to 7.7 GiB
GUARD_MIN_AVAILABLE_MIB = 2560
GUARD_MAX_SWAP_GROWTH_MIB = 2048
GUARD_INTERVAL_S = 2.0

PREPARED_DIR = "strata"  # beside the model's files
TRUNK = "trunk40.gguf"
PACK = "pack"
PACK_RESIDENT = "pack-resident"
ENGINE_EXPERTS = "experts.bin"  # what an engine started with STRATA_ARENA_MMAP=1 writes into the pack; never made by the launcher
RT = "rt"
MTP_WORK = "mtp-bf16"  # the fetched tensors of the MTP layer, kept between runs until the layer is made (an interrupted fetch resumes)
PROFILE = "expert-profile-40x256.bin"
DRAFT_VOCAB = "draft_vocab.bin"
DFLASH2_PACK = "dflash2.pack"
# The MTP layer is made from Qwen's own weights, not cut from the GGUF's blk.40: Qwen replaced them on 2026-12-07 (Hugging Face revision
# e45bb952, "Update MTP weights (1207)"), the GGUFs still hold the old ones, and the new layer drafts code 20.5 % and the brain's own requests
# 14.7 % faster on this machine, Italian 2.0 % slower (docs/amd-rdna3.md, Strata v0.2.31 and Qwen's new MTP layer). The layer's files say which
# revision they were made from in MTP_SOURCE, written last; one made from anything else (the earlier cut from blk.40 has none) is stale.
MTP_REPO = "Qwen/Qwen4-35B-A3B"
MTP_REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
MTP_SOURCE = "source.txt"
MTP_SOURCE_TEXT = "%s@%s\n" % (MTP_REPO, MTP_REVISION)
# what scripts/strata-q4-prep.sh leaves in rt/ (tools/mtp_rt.py writes dense.bin, dense.txt, experts.bin and experts.txt; the preparation
# writes MTP_SOURCE after them and DRAFT_VOCAB last), and in the pack
RT_FILES = ("dense.bin", "dense.txt", "experts.bin", "experts.txt", MTP_SOURCE, DRAFT_VOCAB)
PREP_COMMAND = "scripts/strata-q4-prep.sh"


def last_value(args: list, flag: str) -> str:
    """The value after the last `flag` of `args`: the one the engine takes when an option is repeated."""
    return args[len(args) - 1 - args[::-1].index(flag) + 1]


def prepared_dir(descriptor: dict) -> str:
    return os.path.join(os.path.dirname(descriptor["path"]), PREPARED_DIR)


def prepared_paths(descriptor: dict) -> dict:
    """Where the prepared files of this model are (or will be): trunk, pack, its links for the resident mode, rt, the work directory of
    the MTP layer's tensors, profile, the DFlash2 drafter's pack and the dir that holds them."""
    base = prepared_dir(descriptor)
    return {"dir": base, "trunk": os.path.join(base, TRUNK), "pack": os.path.join(base, PACK),
            "pack_resident": os.path.join(base, PACK_RESIDENT), "rt": os.path.join(base, RT),
            "mtp_work": os.path.join(base, MTP_WORK), "profile": os.path.join(base, PROFILE), "dflash2": os.path.join(base, DFLASH2_PACK)}


def geometry_problems(descriptor: dict) -> list:
    """Why the compiled shape cannot read this model, one text per fact that differs (empty: it can). Only the file's header counts."""
    params = descriptor.get("params") or {}
    out = []
    for key, want in GEOMETRY.items():
        name = {"trunk_layers": "layers outside the MTP block"}.get(key, key)
        if params.get(key) is None:
            out.append("%s is not in the file" % name)
        elif params[key] != want:
            out.append("%s = %s, expected %s" % (name, params[key], want))
    return out


def _mtime(path: str):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def model_mtime(descriptor: dict) -> float:
    """The newest modification time among the files of the model: what the trunk is cut from."""
    return max((_mtime(path) or 0.0) for path in descriptor.get("files") or [descriptor["path"]])


def trunk_is_stale(descriptor: dict) -> bool:
    """The trunk is older than a file of the model (a shard replaced or copied since): it is cut from the shards, so it is made again."""
    return (_mtime(prepared_paths(descriptor)["trunk"]) or 0.0) < model_mtime(descriptor)


def rt_is_stale(descriptor: dict) -> bool:
    """The MTP layer was not made from Qwen's pinned revision: its `source.txt` is missing or says another. It is not cut from the model's
    files, so a shard's age says nothing; the draft vocabulary comes from firemine's list and is checked by its content."""
    try:
        with open(os.path.join(prepared_paths(descriptor)["rt"], MTP_SOURCE), encoding="utf-8", errors="replace") as stream:
            return stream.read() != MTP_SOURCE_TEXT
    except OSError:
        return True


def resident_pack_names(descriptor: dict) -> list:
    """What `pack-resident/` links to: every entry of `pack/` but the engine-written experts.bin, sorted (empty without a pack)."""
    try:
        return sorted(set(os.listdir(prepared_paths(descriptor)["pack"])) - {ENGINE_EXPERTS})
    except OSError:
        return []


def resident_pack_problem(descriptor: dict):
    """Why `pack-resident/` is not the pack without its experts.bin, or None when it is: the resident mode reads the experts from the trunk
    and refuses a pack directory that holds the engine-written file, and the directory must follow the pack when this is made again."""
    paths = prepared_paths(descriptor)
    linked = paths["pack_resident"]
    try:
        have = sorted(os.listdir(linked))
    except OSError:
        return "%s/%s/ is missing" % (PREPARED_DIR, PACK_RESIDENT)
    if have != resident_pack_names(descriptor):
        return "%s/%s/ does not match %s/%s/" % (PREPARED_DIR, PACK_RESIDENT, PREPARED_DIR, PACK)
    for name in have:
        link = os.path.join(linked, name)
        if not os.path.islink(link) or os.path.realpath(link) != os.path.realpath(os.path.join(paths["pack"], name)):
            return "%s/%s/%s is not a link to %s/%s/%s" % (PREPARED_DIR, PACK_RESIDENT, name, PREPARED_DIR, PACK, name)
    return None


def prepared_problems(descriptor: dict) -> list:
    """What is wrong with the prepared files of this model, one sentence each: a file that is not there, a trunk older than the model's
    files (a replaced shard makes it stale: the pack holds offsets into the trunk, which is cut from the shards), or an MTP layer that
    is not Qwen's pinned revision (scripts/strata-q4-prep.sh makes them again). [] when all is well. The DFlash2 drafter's pack is not in it: only a start that asks for
    that drafter needs it (`dflash2_problem`)."""
    paths = prepared_paths(descriptor)
    problems = []
    if not (os.path.isfile(paths["trunk"]) and os.path.getsize(paths["trunk"])):
        problems.append("%s/%s is missing" % (PREPARED_DIR, TRUNK))
    elif classify.check_pack(paths["pack"])[0]:
        problems.append("%s/%s/ is missing or unfinished" % (PREPARED_DIR, PACK))
    else:
        found = resident_pack_problem(descriptor)
        if found:
            problems.append(found)
    for name in RT_FILES:
        if name != MTP_SOURCE and not os.path.isfile(os.path.join(paths["rt"], name)):  # its absence is the staleness below
            problems.append("%s/%s/%s is missing" % (PREPARED_DIR, RT, name))
    if not os.path.isfile(paths["profile"]):
        problems.append("%s/%s is missing" % (PREPARED_DIR, PROFILE))
    if not problems and trunk_is_stale(descriptor):
        problems.append("%s/%s is older than the model's files" % (PREPARED_DIR, TRUNK))
    if not problems and rt_is_stale(descriptor):
        problems.append("%s/%s/ is not the MTP layer of Qwen's pinned revision (%s@%s)" % (PREPARED_DIR, RT, MTP_REPO, MTP_REVISION[:8]))
    return problems


def dflash2_problem(descriptor: dict, models_dir=None):
    """Why the DFlash2 drafter cannot be used for this model (a sentence that says what to run), or None when its pack is made. The pack is
    the checkpoint's weights packed for the engine (`scripts/strata-q4-prep.sh` makes it from the checkpoint dflash2.find_checkpoint finds),
    so one made from a checkpoint that has been replaced since is made again."""
    command = "run %s %s" % (PREP_COMMAND, descriptor["path"])
    pack = prepared_paths(descriptor)["dflash2"]
    checkpoint, why = dflash2.find_checkpoint(descriptor, models_dir)
    if not (os.path.isfile(pack) and os.path.getsize(pack)):
        return "%s/%s is missing: %s" % (PREPARED_DIR, DFLASH2_PACK, command if checkpoint else why)
    if checkpoint and (_mtime(pack) or 0.0) < checkpoint["mtime"]:
        return "%s/%s is older than the checkpoint %s: %s" % (PREPARED_DIR, DFLASH2_PACK, checkpoint["dir"], command)
    return None


def page_cache_files(descriptor: dict) -> list:
    """Every file the engine reads for this model: the shards, and what the preparation left beside them (the trunk, the pack with an
    experts.bin an earlier engine may have written, the MTP layer, the DFlash2 pack)."""
    files = list(descriptor.get("files") or [descriptor["path"]])
    for root, _, names in os.walk(prepared_dir(descriptor)):
        files += [os.path.join(root, name) for name in sorted(names)]
    return files


class StrataQ4Adapter(EngineAdapter):
    name = "strata-q4"
    OPTIONS = {"max_context": int, "kv": str, "kv_resident": int, "vram_reserve_mib": int, "expert_cache": str, "prefill": str,
               "spec": int, "gpu": int, "drafter": str}
    # `resident_experts` and `conversation_cache_mib` are set by the matrix's row only (a start option cannot): the mode of a model whose
    # experts do not all fit in the VRAM cache, and the RAM its conversation cache was counted at

    def __init__(self, exe: str, python: str, root: str, state_dir: str, extra_args=(), port_base: int = 18160, env=None,
                 kv_type: str = "q4_0", kv_resident_cells: int = 32768, spec: int = 4, dflash2_spec: int = 8, models_dir=None):
        if kv_type not in KV_TYPES:
            raise ValueError("strata_q4 kv_type must be one of %s" % ", ".join(KV_TYPES))
        if isinstance(kv_resident_cells, bool) or not isinstance(kv_resident_cells, int) or kv_resident_cells < 0:
            raise ValueError("strata_q4 kv_resident_cells must be a whole number of cells (0: the whole K/V in VRAM)")
        for key, value in (("spec", spec), ("dflash2_spec", dflash2_spec)):
            if isinstance(value, bool) or not isinstance(value, int) or value < SPEC_MIN:
                raise ValueError("strata_q4 %s must be a whole number, at least %d (the verify window: a native pack is refused "
                                 "below that)" % (key, SPEC_MIN))
        self.exe = exe
        self.python = python
        self.root = root  # upstream Strata's checkout at v0.2.31 with the patch (scripts/build-strata-q4.sh)
        self.state_dir = state_dir
        self.extra_args = list(extra_args)  # after the launcher's flags: the engine takes the last of a repeated option
        self.port_base = port_base
        # the engine's own variables: set over ENV, in the run config, which the server hands on to the engine. A null removes one, as for the
        # other engines: it is left out of the run config (the server would write the string "None") and out of the server's own
        # environment, which the engine inherits
        self.env = dict(env or {})
        for key, value in self.env.items():
            if not isinstance(key, str) or not (value is None or isinstance(value, str)):
                raise ValueError("strata_q4 env: %r must map to a string or null" % key)
        self.kv_type = kv_type  # --kv: q4_0 holds 524288 tokens of Qwen4's 10 attention layers in 2.8 GiB
        # --kv-resident: K/V streaming. A context over this many cells per attention layer keeps that many in VRAM and the whole K/V pinned
        # in RAM: 98.97 to 99.86 % of the K/V block reads hit VRAM at 524288 tokens, the whole expert cache stays in VRAM
        self.kv_resident_cells = kv_resident_cells
        self.spec = spec  # --spec: the verify window of the MTP drafter
        self.dflash2_spec = dflash2_spec  # --spec of the DFlash2 drafter: 8 tokens a block (4 gave 146 against 166 tok/s on code)
        self.models_dir = models_dir  # besides the model's own folder, where a DFlash2 checkpoint is looked for (config `models_dir`)

    @property
    def server(self) -> str:
        return os.path.join(self.root, "terminal", "serve", "server.py")

    def is_built(self) -> bool:
        return executable(self.exe) and executable(self.python) and os.path.isfile(self.server)

    def needs(self) -> dict:
        return {"program": self.exe, "python": self.python, "requirements": [os.path.join(self.root, "terminal", "requirements.txt")]}

    # ------------------------------------------------------------ the prepared files

    @staticmethod
    def preparation(descriptor: dict):
        """Why the files the engine reads are not ready for this model, as a sentence that says what to run, or None when they are
        (or when the model is not one of the engine's: the matrix's gates say that). Looked at on every decision, so files made later
        are seen."""
        if descriptor.get("arch") != classify.QWEN4EXP or geometry_problems(descriptor):
            return None
        problems = prepared_problems(descriptor)
        if not problems and not descriptor.get("ple_file"):
            problems = ["no file of the model holds %s" % classify.PLE_TENSOR]
        if not problems:
            return None
        return "not prepared for strata-q4 (%s): run %s %s" % ("; ".join(problems[:3]) + (" ..." if len(problems) > 3 else ""),
                                                              PREP_COMMAND, descriptor["path"])

    def dflash2_pack(self, descriptor: dict) -> tuple:
        """(pack, problem) of the DFlash2 drafter for the model: the pack's path when it is made, else None and what to run. Looked at
        when a start asks for that drafter, so a pack made later is seen."""
        problem = dflash2_problem(descriptor, self.models_dir)
        return (None, problem) if problem else (prepared_paths(descriptor)["dflash2"], None)

    # ------------------------------------------------------------ launch

    @staticmethod
    def mode(options: dict) -> tuple:
        """(resident, drafter) of a start: the row's resident RAM mode, and `mtp` unless the DFlash2 drafter is asked for."""
        return bool(options.get("resident_experts")), options.get("drafter") or "mtp"

    def mode_env(self, options: dict) -> dict:
        resident, drafter = self.mode(options)
        return {**ENV, **(RESIDENT_ENV if resident else {}), **(DFLASH2_ENV if drafter == "dflash2" else {}), **self.env}

    def mode_variables(self, options: dict) -> dict:
        """The variables that differ by the start, with the config's `env` over them: what the launch record keeps (they are run conditions:
        the table in anonymous RAM and the drafter's head move the speed by about 10 %). ENV, the same for every start, is not in it."""
        resident, drafter = self.mode(options)
        return {**(RESIDENT_ENV if resident else {}), **(DFLASH2_ENV if drafter == "dflash2" else {}), **self.env}

    def engine_env(self, options: dict = None) -> dict:
        """The variables the run config sets: ENV, the mode's under the config's `env`, a null removing one."""
        return {key: value for key, value in self.mode_env(options or {}).items() if value is not None}

    def removed_env(self, options: dict = None) -> set:
        return {key for key, value in self.mode_env(options or {}).items() if value is None}

    def check_options(self, options: dict) -> dict:
        out = super().check_options(options)
        if out.get("kv") not in (None,) + KV_TYPES:
            raise ValueError("kv must be one of %s" % ", ".join(KV_TYPES))
        if out.get("drafter") not in (None,) + DRAFTERS:
            raise ValueError("drafter must be one of %s" % ", ".join(DRAFTERS))
        if "spec" in out and out["spec"] < SPEC_MIN:
            raise ValueError("spec must be at least %d" % SPEC_MIN)
        return out

    def engine_args(self, descriptor: dict, options: dict) -> list:
        missing = self.preparation(descriptor)
        resident, drafter = self.mode(options)
        if not missing and drafter == "dflash2":
            missing = dflash2_problem(descriptor, self.models_dir)
        if missing:  # a stop the Control Center reports as a launch failure, rather than an engine that exits at once
            raise FileNotFoundError(missing)
        if resident and not options.get("conversation_cache_mib"):  # the engine would size it from MemAvailable, and the RAM counted is the matrix's
            raise ValueError("the resident mode needs the matrix's conversation_cache_mib")
        paths = prepared_paths(descriptor)
        context = options.get("max_context")
        # K/V streaming only when the context is longer than the cells kept (the engine's own rule for a shorter one is a smaller cache)
        kv_resident = options["kv_resident"] if "kv_resident" in options else self.kv_resident_cells
        args = ["--pack", paths["pack_resident" if resident else "pack"], "--native", paths["trunk"],
                "--native-dense-gguf", paths["trunk"], "--ple-gguf", descriptor["ple_file"], "--expert-profile", paths["profile"],
                "--expert-cache", str(options.get("expert_cache") or "auto"), "--prefill", str(options.get("prefill") or PREFILL),
                "--kv", options.get("kv") or self.kv_type, "--ple-io", PLE_IO_RESIDENT if resident else PLE_IO]
        if context:
            args += ["--max-context", str(context)]
        if options.get("vram_reserve_mib"):
            args += ["--vram-reserve-mib", str(options["vram_reserve_mib"])]
        if kv_resident and (not context or context > kv_resident):
            args += ["--kv-resident", str(kv_resident)]
        if drafter == "dflash2":
            # the server adds `--draft dflash2 --draft-model ... --draft-fallback none` from the run config's keys (run_config); the window and
            # the vocabulary file it decides by are the person's (user_args)
            args += ["--spec", str(options.get("spec") or self.dflash2_spec), "--mtp-draft-vocab", os.path.join(paths["rt"], DRAFT_VOCAB)]
        else:
            args += ["--mtp", paths["rt"], "--spec", str(options.get("spec") or self.spec), "--spec-min-p", SPEC_MIN_P]
        if resident:
            args += ["--resident-experts", "--adapt-async", ADAPT_ASYNC, "--conversation-cache-mib", str(options["conversation_cache_mib"]),
                     "--adapt-swaps", str(ADAPT_SWAPS)]
        return args + self.extra_args

    def run_config(self, model: dict, options: dict) -> dict:
        descriptor = model["descriptor"]
        paths = prepared_paths(descriptor)
        config = {"exe": os.path.abspath(self.exe), "args": self.engine_args(descriptor, options), "cwd": self.root,
                  "tokenizer": os.path.join(paths["pack"], "tokenizer"), "model_name": model["id"], "host": LOOPBACK,
                  "gpu": options.get("gpu", 0), "backend": "hip", "arch": ARCH, "env": self.engine_env(options),
                  "log": os.path.join(self.state_dir, "logs", "strata-q4-engine-%s.log" % model["id"])}
        if self.mode(options)[1] == "dflash2":
            # the server's drafting step (strata_control/drafting.py): a config that names its own pack lifts the Flash-Next-only gate and
            # puts the drafter's flags on the argv; `user_args` are the options the person chose, which it puts last over every argument of
            # the same flag. They hold the value the engine would take from `args`, the last one, so a `--spec` or a `--draft-conf` of
            # `extra_args` stays the person's (an overgear arm's); without a `--draft-conf` there, the launcher's
            args = config["args"]
            confidence = last_value(args, "--draft-conf") if "--draft-conf" in args else DFLASH2_CONF
            config.update({"drafting": "dflash2", "dflash2": {"pack": paths["dflash2"], "family": DFLASH2_FAMILY, "tap": DFLASH2_TAP},
                           "user_args": ["--spec", last_value(args, "--spec"), "--draft-conf", confidence,
                                         "--mtp-draft-vocab", last_value(args, "--mtp-draft-vocab")]})
        return config

    def config_path(self, model_id: str) -> str:
        return os.path.join(self.state_dir, "run", "strata-q4-%s.json" % model_id)

    def build_launch(self, model: dict, options: dict, port: int) -> LaunchSpec:
        path = self.config_path(model["id"])
        config = self.run_config(model, options)  # stops the start when a prepared file is missing
        argv = [self.python, self.server, "--engine", "strata", "--config", path, "--port", str(port),
                "--host", LOOPBACK, "--no-api-key", "--offline"]
        removed = self.removed_env(options)
        env = {key: value for key, value in os.environ.items() if key not in removed}
        resident = self.mode(options)[0]
        return LaunchSpec(argv, env, self.root, {path: json.dumps(config, indent=1) + "\n"}, env_set=self.mode_variables(options),
                          drop_cache=page_cache_files(model["descriptor"]) if resident else [],
                          memory_guard=MemoryGuard(GUARD_MIN_AVAILABLE_MIB, GUARD_MAX_SWAP_GROWTH_MIB, GUARD_INTERVAL_S) if resident else None)

    def is_ready(self, port: int, timeout: float = 1.0) -> bool:
        status, body = get_json(port, "/health", timeout)
        return (status == 200 and isinstance(body, dict) and body.get("service") == "strata"
                and body.get("loaded") is True)

    def describe(self) -> dict:
        return {**super().describe(), "binary": self.exe, "python": self.python, "root": self.root, "kv_type": self.kv_type,
                "kv_resident_cells": self.kv_resident_cells, "spec": self.spec, "dflash2_spec": self.dflash2_spec}
