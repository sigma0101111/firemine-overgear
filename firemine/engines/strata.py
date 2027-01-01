"""Strata adapter: upstream Strata's Python server, run from the pinned checkout, which starts upstream's engine.

    <venv python> <root>/terminal/serve/server.py --engine strata --config <state>/run/strata-<id>.json
        --port P --host 127.0.0.1 --no-api-key --offline          (cwd = <root>)

<root> is the checkout that scripts/build-strata.sh keeps at the pinned commit with firemine's patches
(~/.cache/firemine/strata), the one strata-inkling runs from too; the engine is `build-strata/strata`. The run config holds
what the server reads: exe, args, cwd, tokenizer, model_name, host, gpu, backend, drafting, env, log and user_args. The server
ignores a "port" key in it, so the port is always on the command line. `backend: hip` makes the server number the GPU as HIP
does (HIP_VISIBLE_DEVICES = gpu) and read the card's memory from sysfs.

The server applies its own rules to the arguments before it starts the engine, and this adapter writes the config so that they
keep the launcher's choices (docs/multi-engine.md, "Preparing Strata"):

- Drafting (strata_control/drafting.py `apply`): `drafting` names the drafter this adapter chose, `dflash2` or `mtp`, and
  `user_args` pins `--spec`, `--draft-conf` and `--draft-model` to the values the arguments end with (strata.extra_args
  included), so the server neither works out the window and the confidence for this card itself nor looks for its own pack
  under another name. The model is served under its registry id (`model_name`: what /v1/models lists and the clients send).
  The server does not recognise that name, so it decides by the file (`file_fit`: the architecture, hidden size and
  vocabulary of the GGUF header against the drafter pack), which accepts Qwen3.8-Flash-Next files as it does the name
  `qwen3.8-flash-next-iq3_xxs` the A/B used. By name it refuses DFlash2 for an id that contains `coder`, `swift` or `nvfp4`
  (upstream has no acceptance numbers for those) and starts the MTP layer.
- Added by the server itself: `--serve`, `--draft-fallback none`, `--conversation-cache-min-tokens 1024`, and the environment
  STRATA_OFFLINE=1, MALLOC_ARENA_MAX=2, STRATA_ROUTE_TAIL_SKIP=0.

Pictures (strata.vision, "cpu" by default): Qwen3.8-Flash-Next has a vision encoder, which the GGUF of the text model does not
hold: its own file, `mmproj-Qwen3.8-Flash-Next-BF16.gguf`, in the model's directory. When exactly one `mmproj-*.gguf` whose header
says `general.architecture = clip` sits there and the picture reader is built (`build-strata/vision/bin/strata-vision`, by
scripts/build-strata.sh), the run config gets a "vision" section and the engine `--vision`. The reader runs on the CPU: it takes
nothing from the card (upstream's GPU reader would take its room of at least 2 GiB from the expert cache at every start: on HIP
the cache cannot shrink, `--vram-elastic` is NVIDIA only). `--vision` itself costs the engine 6 MiB, the image position table.
The server starts the reader with the first picture and stops it when idle (`elastic`), and puts the picture's rows where the
prompt has the image tokens. A picture becomes at most `vision_max_tokens` tokens (1024): the server's own limit for a CPU
reader, 300, misread small text in a screenshot that 1024 read right. "off" leaves pictures out.

Readiness (serve/server.py main): the port stays closed while the model loads, then GET /health answers
{"service": "strata", "loaded": true, ...}.
"""
from __future__ import annotations

import json
import os
import re

from .. import gguf
from .base import LOOPBACK, EngineAdapter, LaunchSpec, executable, get_json

PROFILE_FULL = "expert-profile.bin"        # the 48 x 512 experts of Qwen3.8-Flash-Next
PROFILE_CODER = "expert-profile-coder.bin"  # the 256-expert Coder variant
VERIFY_WINDOW = 4  # --spec: a native pack is refused below 2 (generate.cpp); drafts come from prompt lookup
TUNING_VARIABLE = "STRATA_HIPBLASLT_TUNING"  # engine/src/prefill: the prompt path's hipBLASLt solution table
# STRATA_PREFILL_CPU_SHARE (engine/src/prefill/prefill.cpp): a prompt chunk under 3072 tokens hands the idle decode CPU pool part
# of the experts the card would otherwise read over PCIe. Nothing sets it by default on this card (measured with the fork: off,
# 1562-token prompts read 24 % slower).
# STRATA_HC_UPMIX: on gfx11 the prompt's hyper-connection up projection and its mix in one matrix-core kernel. It sums in another
# order than hipBLASLt (mixed rel RMS at most 3.5e-7, first-token KL at most 0.00025 at 16K-32K, measured with the fork) and read a
# 32K prompt 1.5-2.5 % faster on the RX 7900 XTX (docs/amd-rdna3.md).
# GPU_PINNED_MIN_XFER_SIZE (MiB): ROCclr locks the caller's pageable memory in place, in 32 MiB chunks, for a copy larger
# than this (rocblit.cpp:645); each lock is a KFD SVM range. Unset, the ROCr backend uses 1 MiB, not the 128 of the flag
# table (rocsettings.cpp:60-61), so every pageable copy over 1 MiB is locked, and the conversation cache's park/restore
# copies (117,669,888 bytes each, ordinary host vectors) were freed while still locked; each free made the driver evict
# and restore every queue of the engine (MES + SDMA, the path of the 2026-11-10 hang): about one 10-50 ms eviction per
# request. At 1048576 nothing is locked and ROCclr stages the copies: 1 short eviction in 48 requests against 55-57 in
# 49 (0 in 28 against 27 in 28 on 2026-11-12), decode +1.0 % (median, paired), request time -0.8 % on the RX 7900 XTX
# (docs/amd-rdna3.md; measured with the fork's conversation cache). Upstream sets it only for integrated GPUs.
# STRATA_ENGINE_NICE=0: the server starts the engine +5 nice when the machine has an integrated GPU (meant for a desktop drawn
# by an APU, where the engine's CPU pool spins on every core but one); this machine's engine is not niced.
ENV = {"STRATA_PREFILL_CPU_SHARE": "auto", "STRATA_HC_UPMIX": "1", "GPU_PINNED_MIN_XFER_SIZE": "1048576",
       "STRATA_ENGINE_NICE": "0"}
# generate.cpp --adapt-async 1: the adaptive tier's swaps advance between verify windows instead of a window waiting
# for a whole round (RX 7900 XTX, Flash-Next, the fork: a decode window 28.1 -> 27.1 ms, docs/amd-rdna3.md). Where it does not
# apply (no page-locked RAM copy) the engine runs the blocking tier and says so.
ADAPT_ASYNC = "1"
# generate.cpp --pcie-mode direct: the grouped expert kernel reads the PCIe share of the missed experts straight from the
# page-locked RAM copy, instead of the default's two copy kernels per layer that run even when the share is empty (RX
# 7900 XTX, Flash-Next at --pcie-frac 0.1, the fork: a decode window 0.4 ms shorter, docs/amd-rdna3.md). Measured at shares of
# 0 and 0.1 only, so it goes with a configured pcie_frac up to this one.
PCIE_DIRECT_MAX = 0.15
# engine/src/core/expert_source.cpp: how the file tier (experts neither the VRAM cache nor the RAM budget holds, read from the
# GGUF files) reads: "direct" with O_DIRECT, "cached" through the OS file cache, "auto" as the engine decides.
FILE_TIER_VARIABLE = "STRATA_UNBUFFERED_LOAD"
FILE_TIERS = {"direct": "1", "cached": "0", "auto": None}
# generate.cpp --draft: where the drafts come from. "dflash2" is the DFlash2 block drafter in dflash2_dir, packed by
# engines/strata/tools/dflash2_fetch.py, with no MTP layer loaded and its head over the MTP's draft vocabulary
# (mtp_dir/draft_vocab.bin); "mtp" is the MTP layer in mtp_dir; "auto" (the default) is DFlash2 when its pack and that
# vocabulary are there and the MTP layer otherwise. On the RX 7900 XTX DFlash2 answered 6-7 % faster on the work probe and
# 8-14 % faster after 16K-32K prompts (docs/amd-rdna3.md, the fork). The window and the confidence are those measured for this
# card, which holds about 8,400 of the 24,576 experts; strata.extra_args, passed last, override them (--spec, --draft-conf)
# for an A/B. Upstream has no separate confidence for sampled requests.
DRAFTERS = ("auto", "mtp", "dflash2")
DFLASH2_PACK = "qwen3.8-flash-next-dflash2.q4_0-selq4.pack"  # tools/dflash2_fetch.py PACK_NAME
DFLASH2_WINDOW = 6
DFLASH2_CONF = 0.5
# the options of a DFlash2 start that user_args pins (module docstring)
PINNED_DRAFT_FLAGS = ("--spec", "--draft-conf", "--draft-model")
VISIONS = ("cpu", "off")  # the picture reader: on the CPU (nothing from the card) or no pictures
MMPROJ_PREFIX = "mmproj-"  # the vision projector's file name, as its makers ship it (llama.cpp's convention)


def rope_args(max_context, trained) -> list:
    """generate.cpp --rope-scaling: a context past the length the model was trained on rescales the rotary angles
    with YaRN by the ratio of the two (the engine logs "rope scaling yarn, factor 2 ... against a trained context of
    262144"). The scaling holds for the whole run and changes every position, so it is passed only past that length."""
    if not max_context or not trained or max_context <= trained:
        return []
    return ["--rope-scaling", "yarn", "--rope-scale", repr(max_context / trained), "--yarn-orig-ctx", str(trained)]


def hipblaslt_version(rocm_path: str):
    """The installed hipBLASLt as the number its tables are named by (1.2.2 -> 100202), or None."""
    try:
        with open(os.path.join(rocm_path, "include", "hipblaslt", "hipblaslt-version.h"), encoding="utf-8") as stream:
            text = stream.read()
    except OSError:
        return None
    parts = [re.search(r"#define\s+HIPBLASLT_VERSION_%s\s+(\d+)" % name, text) for name in ("MAJOR", "MINOR", "PATCH")]
    if not all(parts):
        return None
    major, minor, patch = (int(part.group(1)) for part in parts)
    return major * 100000 + minor * 100 + patch


def last_value(args: list, flag: str):
    """The value of the last `flag` in `args` (the engine takes the last of a repeated option), or None."""
    for index in range(len(args) - 2, -1, -1):
        if args[index] == flag:
            return args[index + 1]
    return None


class StrataAdapter(EngineAdapter):
    name = "strata"
    OPTIONS = {"max_context": int, "kv": str, "kv_resident": int, "resident_budget_gib": int, "vram_reserve_mib": int,
               "expert_cache": str, "prefill": str, "file_tier": str, "spec": int, "gpu": int,
               "conversation_cache_mib": int, "vision": str}
    KV_TYPES = ("int8", "k8v4", "q4_0", "fp16")  # generate.cpp --kv

    def __init__(self, exe: str, python: str, root: str, state_dir: str, profile_dir: str, tuning_dir: str,
                 mtp_dir=None, extra_args=(), port_base: int = 18095, env=None, rocm_path: str = "/opt/rocm",
                 gfx_of=None, kv_type: str = "int8", pcie_frac=None, drafter: str = "auto", dflash2_dir=None,
                 vision: str = "cpu", vision_exe=None, vision_max_tokens: int = 1024):
        if kv_type not in self.KV_TYPES:
            raise ValueError("strata kv_type must be one of %s" % ", ".join(self.KV_TYPES))
        if pcie_frac is not None and not 0 <= pcie_frac <= 1:
            raise ValueError("strata pcie_frac must be between 0 and 1, or null for the engine's own rule")
        if drafter not in DRAFTERS:
            raise ValueError("strata drafter must be one of %s" % ", ".join(DRAFTERS))
        if vision not in VISIONS:
            raise ValueError("strata vision must be one of %s" % ", ".join(VISIONS))
        if isinstance(vision_max_tokens, bool) or not isinstance(vision_max_tokens, int) or vision_max_tokens < 1:
            raise ValueError("strata vision_max_tokens must be a whole number of tokens, at least 1")
        self.vision = vision
        self.vision_exe = vision_exe  # the picture reader (strata-vision, built by scripts/build-strata.sh)
        self.vision_max_tokens = vision_max_tokens  # the most tokens one picture becomes (the reader's --max-tokens)
        self.drafter = drafter
        self.dflash2_dir = dflash2_dir
        self.kv_type = kv_type
        # generate.cpp --pcie-frac: the share of the experts missing from VRAM that the GPU reads over PCIe instead
        # of the CPU computing them; None leaves the engine's rule
        self.pcie_frac = pcie_frac
        self.exe = exe
        self.python = python
        self.root = root  # upstream Strata's checkout at the pin (scripts/build-strata.sh)
        self.state_dir = state_dir
        # files that stay in this repository (engines/strata) beside the engine, not in the checkout: the expert profiles
        # (profile_dir) and the hipBLASLt solution tables (tuning_dir, <gfx>-hipblaslt-<version>.txt)
        self.profile_dir = profile_dir
        self.tuning_dir = tuning_dir
        self.mtp_dir = mtp_dir
        self.extra_args = list(extra_args)
        self.port_base = port_base
        self.env = dict(env or {})  # engine environment from the config; wins over what the launcher sets
        self.rocm_path = rocm_path
        self.gfx_of = gfx_of  # GPU index -> "gfx1201", or None when unknown

    @property
    def server(self) -> str:
        return os.path.join(self.root, "terminal", "serve", "server.py")

    def is_built(self) -> bool:
        return executable(self.exe) and executable(self.python) and os.path.isfile(self.server)

    def needs(self) -> dict:
        return {"program": self.exe, "python": self.python, "requirements": [os.path.join(self.root, "terminal", "requirements.txt")]}

    def mtp_ready(self) -> bool:
        return bool(self.mtp_dir) and os.path.isfile(os.path.join(self.mtp_dir, "dense.txt"))

    def dflash2_files(self) -> tuple:
        """The DFlash2 pack and the draft vocabulary its head reads (None where a directory is not configured)."""
        pack = os.path.join(self.dflash2_dir, DFLASH2_PACK) if self.dflash2_dir else None
        vocab = os.path.join(self.mtp_dir, "draft_vocab.bin") if self.mtp_dir else None
        return pack, vocab

    def dflash2_ready(self) -> bool:
        return all(path and os.path.isfile(path) for path in self.dflash2_files())

    def chosen_drafter(self) -> str:
        """The drafter a start gets: "auto" takes DFlash2 when its files are there."""
        if self.drafter == "auto":
            return "dflash2" if self.dflash2_ready() else "mtp"
        return self.drafter

    def draft_args(self, options: dict) -> list:
        """The verify window and the drafter. A DFlash2 that is configured but missing stops the start (an OSError the
        Control Center reports as a launch failure) rather than running with the MTP layer in its place."""
        if self.chosen_drafter() == "dflash2":
            pack, vocab = self.dflash2_files()
            if not self.dflash2_ready():
                raise FileNotFoundError("strata.drafter is dflash2 but %s is missing: make it with python "
                                        "tools/dflash2_fetch.py fetch (engines/strata, venv-strata), and the MTP's "
                                        "draft_vocab.bin in strata.mtp_dir" % (pack if not (pack and os.path.isfile(pack))
                                                                              else vocab))
            return ["--spec", str(DFLASH2_WINDOW), "--draft", "dflash2", "--draft-model", pack,
                    "--mtp-draft-vocab", vocab, "--draft-conf", repr(DFLASH2_CONF)]
        args = ["--spec", str(max(2, options.get("spec") or VERIFY_WINDOW)), "--spec-min-p", "0.5"]
        if self.mtp_ready():
            args += ["--mtp", self.mtp_dir]  # the MTP drafter proposes tokens besides the lookup
        return args

    def tuning_table(self, gpu: int):
        """Strata's hipBLASLt solution table for this GPU's architecture and the installed hipBLASLt
        (<tuning_dir>/<gfx>-hipblaslt-<version>.txt), or None. Without one the prompt path multiplies
        through plain hipBLAS, several times slower on some shapes (2026-11-24, upstream's own table of 28 rows
        left a 32K prompt at 2131 tok/s where this one's 105 rows read it at 2750). The engine itself refuses a table
        made for another architecture or version."""
        gfx = self.gfx_of(gpu) if self.gfx_of else None
        version = hipblaslt_version(self.rocm_path)
        if not gfx or version is None:
            return None
        path = os.path.join(self.tuning_dir, "%s-hipblaslt-%d.txt" % (gfx, version))
        return path if os.path.isfile(path) else None

    def engine_env(self, options: dict) -> dict:
        table = self.tuning_table(options.get("gpu", 0))
        unbuffered = FILE_TIERS[options.get("file_tier") or "auto"]
        return {**ENV, **({TUNING_VARIABLE: table} if table else {}),
                **({FILE_TIER_VARIABLE: unbuffered} if unbuffered else {}), **self.env}

    def check_options(self, options: dict) -> dict:
        out = super().check_options(options)
        if out.get("kv") not in (None,) + self.KV_TYPES:
            raise ValueError("kv must be one of %s" % ", ".join(self.KV_TYPES))
        if out.get("file_tier") not in (None,) + tuple(FILE_TIERS):
            raise ValueError("file_tier must be one of %s" % ", ".join(FILE_TIERS))
        if out.get("vision") not in (None,) + VISIONS:
            raise ValueError("vision must be one of %s" % ", ".join(VISIONS))
        if (out.get("kv_resident") or 0) < 0:
            raise ValueError("kv_resident must be 0 (the whole K/V in VRAM) or the cells per layer kept in VRAM")
        return out

    def engine_args(self, descriptor: dict, options: dict) -> list:
        facts = descriptor.get("strata") or {}
        experts = descriptor["params"].get("num_experts")
        profile = PROFILE_CODER if experts == 256 else PROFILE_FULL
        args = ["--pack", facts.get("pack_dir") or "", "--native", descriptor["path"],
                "--expert-profile", os.path.join(self.profile_dir, profile),
                "--expert-cache", str(options.get("expert_cache") or "auto"),
                "--prefill", str(options.get("prefill") or "auto"),
                "--kv", options.get("kv") or self.kv_type, "--adapt-async", ADAPT_ASYNC]
        # --conversation-cache-mib: RAM for parked conversations, so that coming back to one (another opencode
        # session) restores its state instead of reading its prompt again
        for flag, key in (("--max-context", "max_context"), ("--kv-resident", "kv_resident"),
                          ("--resident-budget-gib", "resident_budget_gib"), ("--vram-reserve-mib", "vram_reserve_mib"),
                          ("--conversation-cache-mib", "conversation_cache_mib")):
            if options.get(key):
                args += [flag, str(options[key])]
        if self.pcie_frac is not None:
            args += ["--pcie-frac", str(self.pcie_frac)]
            if self.pcie_frac <= PCIE_DIRECT_MAX:
                args += ["--pcie-mode", "direct"]
        args += rope_args(options.get("max_context"), descriptor["params"].get("max_position_embeddings"))
        return args + self.draft_args(options) + self.extra_args

    @staticmethod
    def mmproj_file(descriptor: dict):
        """The vision projector beside the model: the one `mmproj-*.gguf` in the model's directory whose GGUF header says
        general.architecture = clip, else None (none, an unreadable one, or several: a file is never picked by listing order)."""
        directory = os.path.dirname(descriptor["path"])
        try:
            names = [name for name in os.listdir(directory) if name.startswith(MMPROJ_PREFIX) and name.endswith(".gguf")]
        except OSError:
            return None
        found = []
        for name in names:
            path = os.path.join(directory, name)
            try:
                if gguf.read_file(path).metadata.get("general.architecture") == "clip":
                    found.append(path)
            except (OSError, ValueError):
                continue
        return found[0] if len(found) == 1 else None

    def vision_section(self, descriptor: dict, options: dict):
        """The run config's "vision" section, or None: pictures are off, the reader is not built, or no single projector
        sits beside the model. The reader reads the projector and the text model's header and vocabulary (--mmproj, --model)."""
        if (options.get("vision") or self.vision) == "off" or not (self.vision_exe and executable(self.vision_exe)):
            return None
        mmproj = self.mmproj_file(descriptor)
        if not mmproj:
            return None
        return {"exe": os.path.abspath(self.vision_exe), "mmproj": mmproj, "model": descriptor["path"], "gpu": False,
                "elastic": True, "max_tokens": self.vision_max_tokens}

    def run_config(self, model: dict, options: dict) -> dict:
        descriptor = model["descriptor"]
        pack = (descriptor.get("strata") or {}).get("pack_dir") or ""
        args = self.engine_args(descriptor, options)
        vision = self.vision_section(descriptor, options)
        if vision:
            args.append("--vision")  # the engine takes the picture rows; the server adds it itself, with a warning, when missing
        drafting = self.chosen_drafter()
        config = {"exe": os.path.abspath(self.exe), "args": args, "cwd": self.root,
                  "tokenizer": os.path.join(pack, "tokenizer"), "model_name": model["id"], "host": LOOPBACK,
                  "gpu": options.get("gpu", 0), "backend": "hip", "drafting": drafting,
                  "env": self.engine_env(options),
                  "log": os.path.join(self.state_dir, "logs", "strata-engine-%s.log" % model["id"])}
        if drafting == "dflash2":  # the server keeps these over the window and confidence it would work out itself
            config["user_args"] = [part for flag in PINNED_DRAFT_FLAGS for part in (flag, last_value(args, flag))]
        if vision:
            config["vision"] = vision
        return config

    def config_path(self, model_id: str) -> str:
        return os.path.join(self.state_dir, "run", "strata-%s.json" % model_id)

    def build_launch(self, model: dict, options: dict, port: int) -> LaunchSpec:
        path = self.config_path(model["id"])
        argv = [self.python, self.server, "--engine", "strata", "--config", path, "--port", str(port),
                "--host", LOOPBACK, "--no-api-key", "--offline"]
        files = {path: json.dumps(self.run_config(model, options), indent=1) + "\n"}
        return LaunchSpec(argv, dict(os.environ), self.root, files, env_set=dict(self.env))

    def is_ready(self, port: int, timeout: float = 1.0) -> bool:
        status, body = get_json(port, "/health", timeout)
        return (status == 200 and isinstance(body, dict) and body.get("service") == "strata"
                and body.get("loaded") is True)

    def describe(self) -> dict:
        return {**super().describe(), "binary": self.exe, "python": self.python, "root": self.root,
                "mtp": self.mtp_ready(), "drafter": self.chosen_drafter(), "dflash2": self.dflash2_ready(),
                "vision": self.vision, "vision_reader": bool(self.vision_exe and executable(self.vision_exe))}
