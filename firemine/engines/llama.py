"""llama.cpp adapter: llama-server --model <gguf shard 1> --host --port ...

One adapter per llama.cpp build ("flavour"), all of this class: the pinned build (b12977 with firemine's patches) with the Vulkan backend
and with HIP (`llama-vulkan`, `llama-hip`), the second build (`llama-next-vulkan`, `llama-next-hip`: b13448 without a patch, for the
architectures the pinned one does not read, docs/multi-engine.md) and the third (`llama-fm-vulkan`, `llama-fm-hip`: b13448 with overgear's
patches, for the architectures that overgear writes). Readiness
(tools/server): GET /health answers 503 while the model loads and 200 {"status": "ok"} after.
"""
from __future__ import annotations

import functools
import os
import re

from .. import dflash2
from .base import DRAFTERS, LOOPBACK, EngineAdapter, LaunchSpec, executable, get_json

# engine name -> its backend: the one place that says which llama.cpp engine is Vulkan and which is HIP, so that nothing tests an engine by
# its name (the matrix's HIP terms, Mesa's device selector of the Vulkan builds)
FLAVOURS = {"llama-vulkan": "vulkan", "llama-hip": "hip", "llama-next-vulkan": "vulkan", "llama-next-hip": "hip", "llama-fm-vulkan": "vulkan", "llama-fm-hip": "hip"}
# the engines of the third build: they read the architectures that overgear writes (`fm-...`, firemine/llama_arch.py) and nothing else, and no other engine reads one of those
WRITTEN = ("llama-fm-vulkan", "llama-fm-hip")
# KV cache storage (-ctk/-ctv) -> bytes per element: ggml stores q8_0 as 34 and q4_0 as 18 bytes per 32
KV_TYPES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
KV_BLOCK = 32  # the values in a block of each quantized type above
# llama-server's -b, the logical batch (n_batch, common/common.h:480 of 1579b025 and :489 of b13448), which the launcher never passes: no micro-batch is larger
LLAMA_BATCH = 2048
# The values of the start option `load_mode` (llama-server's -lm), which the expert cache is planned for. `none`: the weights that stay in host
# memory are read into pinned, anonymous memory (what the lookup within the graph needs: they cannot be evicted, and the matrix counts them
# against the RAM, with a cache or without, `llama_cache_ram_left_gib`). `mmap`: the file is mapped and its pages are page cache, which the kernel can drop. The
# others are not offered: `auto` is `mmap`, `mlock` and `mmap+mlock` lock pages the matrix does not count, `dio` was not measured.
LOAD_MODES = ("none", "mmap")
CACHE_FLAG = "--moe-cache-mib"  # the flag that starts the expert cache: a build whose llama-server takes it has one (`takes`)
# --spec-draft-p-min of a DSpark drafter, whose confidence head gives each token of a block a probability. DeepSeek-V4.1-Flash UD-IQ1_S, whose
# experts are read from the disk: a token that is refused costs the experts it read (docs/multi-engine.md, "DSpark drafter").
DSPARK_P_MIN = "0.6"


def kv_f16_only(descriptor: dict) -> str | None:
    """Why llama.cpp cannot quantize the K/V cache of this model, or None when it can: a head whose values are not whole blocks of the type. For a K or V head of any layer it makes no context
    ("K cache type q4_0 with block size 32 does not divide n_embd_head_k=80", src/llama-context.cpp:4585-4605 of 1579b025, :4955-4974 of b13448). The key of an indexer it stores in the same type
    with no check (src/llama-memory-hybrid-idx.cpp:50-75), so its rows would begin inside a block. The sizes are the descriptor's `head_sizes` (classify.py): no architecture is named here."""
    sizes = (descriptor.get("params") or {}).get("head_sizes") or {}
    odd = next((values for values in sizes.values() if values % KV_BLOCK), None)
    return None if odd is None else "llama.cpp packs a quantized K/V cache in blocks of %d values, and a head of this model has %d" % (KV_BLOCK, odd)


@functools.lru_cache(maxsize=None)
def _architecture_names(path: str, mtime_ns: int, size: int) -> frozenset:
    """The names in an architectures.txt or a draft-vocabulary.txt, one to a line. The file's time and size are the key: a rebuilt build is read again."""
    with open(path, encoding="utf-8") as stream:
        return frozenset(line.strip() for line in stream if line.strip())


def _listed(server_bin: str, name: str) -> frozenset | None:
    """The names in the list `name` that a build script wrote beside the `bin/` of `server_bin`, or None when it is not known: a program found on PATH has no build directory, and a build made before the list
    existed has no such file. Read again when the file changes."""
    bin_dir = os.path.dirname(server_bin)
    if not bin_dir:
        return None
    path = os.path.join(os.path.dirname(bin_dir), name)
    try:
        info = os.stat(path)
        return _architecture_names(path, info.st_mtime_ns, info.st_size)
    except (OSError, UnicodeDecodeError):
        return None


def draft_architectures(server_bin: str, patched: bool) -> frozenset | None:
    """The GGUF architectures whose MTP drafts read a draft vocabulary (`LLAMA_MTP_DRAFT_VOCAB_FILE`) in the build of `server_bin`: the lines of its `draft-vocabulary.txt`. None of them in a build without
    firemine's patches, and None when a patched build has no such file: it is then taken to read the list for every model, as it was before the file existed."""
    return _listed(server_bin, "draft-vocabulary.txt") if patched else frozenset()


@functools.lru_cache(maxsize=None)
def _holds(path: str, mtime_ns: int, size: int, text: bytes) -> bool:
    """Whether the file has `text` in it. Its time and size are the key: a rebuilt build is read again."""
    with open(path, "rb") as stream:
        return text in stream.read()


def takes(server_bin: str, flag: str) -> bool:
    """Whether the llama-server of this build takes `flag`: the parser of its command line is in the program or in the `libllama-common` beside it (arg.cpp), and the flag's name is in the one that has the
    parser. The files are read (8 MB, once for each build) and the program is not started for its `--help`: the matrix is made at every look at the page, and a start would wake the card. False for a program
    found on PATH, whose libraries are not beside it, and for one that is not there."""
    bin_dir = os.path.dirname(server_bin)
    for path in (server_bin, os.path.join(bin_dir, "libllama-common.so")) if bin_dir else ():
        try:
            info = os.stat(path)
            if _holds(path, info.st_mtime_ns, info.st_size, flag.encode() + b"\0"):
                return True
        except OSError:
            continue
    return False


NO_DRIVER = "no Vulkan driver shows the card"  # the start of `LlamaAdapter.explain`, which `firemine report` tells too


class LlamaAdapter(EngineAdapter):
    # `moe_cache_mib` (--moe-cache-mib: 0 is no cache), `moe_cache_cpu_share` (--moe-cache-cpu-share), `load_mode` (-lm), `threads` (-t, and so
    # -tb) and `draft_ubatch` (--spec-draft-n-ubatch) are the expert cache's (docs/multi-engine.md, "The expert cache"). `prompt_cache_mib` is
    # llama-server's prompt cache (-cram, `--cache-ram`: host RAM that holds the state of the conversations it has left; 0 is none, which also
    # turns `--cache-idle-slots` off): the matrix sizes it to what the RAM allows, and a start may set it (overgear's runs of distinct prompts pass 0)
    # `short_ubatch` is LLAMA_UBATCH_SHORT, `<step>:<cells>[,...]`: prompts are read in steps larger than -ub while at most so many cells of the
    # context are in use ("" is none): the compute buffers are reserved for -ub tokens at the whole context
    # `draft_cpu_moe` (-cmoed) keeps the experts of a drafter file on the host, for a drafter that is a mixture of experts itself: the matrix sets it
    OPTIONS = {"max_context": int, "ubatch": int, "short_ubatch": str, "gpu_layers": int, "cpu_moe_layers": int, "no_repack": bool, "spec": int,
               "draft_vocab": str, "drafter": str, "expert_readahead": bool, "moe_cache_mib": int, "moe_cache_cpu_share": float,
               "load_mode": str, "threads": int, "draft_ubatch": int, "prompt_cache_mib": int, "draft_cpu_moe": bool}
    # a 0 of `threads` or `draft_ubatch` would drop the flag and leave llama.cpp its own choice (every core, the target's -ub) over the row's
    POSITIVE = ("max_context", "ubatch", "threads", "draft_ubatch")

    def __init__(self, name: str, server_bin: str, extra_args=(), port_base: int = 18110, kv_type: str = "f16",
                 env=None, vulkan_device_of=None, gpu: int = 0, models_dir=None, patched: bool = True, defer_to=(), moe_cache: bool = False):
        if kv_type not in KV_TYPES:
            raise ValueError("%s kv_type must be one of %s" % (name, ", ".join(KV_TYPES)))
        if not isinstance(patched, bool):  # "false" in the config file is a string, and a string is true
            raise ValueError("%s patched must be true or false" % name)
        if not isinstance(moe_cache, bool):  # the same: "false" is a string, and a string is true
            raise ValueError("%s moe_cache must be true or false" % name)
        if isinstance(defer_to, str) or any(other not in FLAVOURS or other == name for other in defer_to):
            raise ValueError("%s defer_to must list other llama.cpp engines (%s)" % (name, ", ".join(FLAVOURS)))
        self.name = name
        self.server_bin = server_bin
        self.extra_args = list(extra_args)
        self.port_base = port_base
        self.kv_type = kv_type
        # config `llama.<engine>.env`: set on top of the launcher's environment; null removes a variable, the only
        # way to turn off one llama.cpp reads by presence (GGML_VK_ALLOW_GRAPHICS_QUEUE="0" still turns it on)
        self.env = dict(env or {})
        for key, value in self.env.items():
            if not isinstance(key, str) or not (value is None or isinstance(value, str)):
                raise ValueError("%s env: %r must map to a string or null" % (name, key))
        # The Vulkan build: `vulkan_device_of(gpu)` is Mesa's selector for the launcher's GPU ("pci-0000_03_00_0!",
        # see engines/__init__.py), set as DRI_PRIME so the server sees that GPU only and `--device Vulkan0` is it
        # whatever order RADV lists the devices in. Without it, after a reboot on 2026-11-07, Vulkan0 was the
        # integrated GPU: Qwen3.6-35B-A3B read its prompt at 29 tok/s there (docs/amd-rdna3.md). The config's env
        # can set DRI_PRIME itself, or null to leave the order to Mesa.
        self.vulkan_device_of, self.gpu = vulkan_device_of, gpu
        # besides the model's own folder, where a drafter file is looked for (config `models_dir`)
        self.models_dir = models_dir
        # config `llama.<engine>.patched`: the build carries firemine's patches (scripts/llama-patches). Two start options act only through
        # them, the MTP draft vocabulary and the expert read-ahead: on another build they would do nothing, silently, so they are refused
        self.patched = patched
        # config `llama.<engine>.moe_cache`: the matrix plans an expert cache for this build by itself (b13448's cache: the lookup within the graph, the
        # experts held in the compute buffers). The first pinned build (b12977) has the early one (no lookup within the graph, no compute buffers lent, no
        # direct reads, no --moe-cache-fit), which no series has judged against whole layers on the card: a start has it only when it asks for it
        # (`has_cache`), and the matrix then makes the row for it
        self.moe_cache = moe_cache
        # config `llama.<engine>.defer_to`: engines whose builds are preferred. The matrix refuses, on this engine, an architecture that one
        # of them reads, so that the second llama.cpp runs only what the pinned one cannot, and a model keeps its patches
        self.defer_to = tuple(defer_to)

    def build_env(self) -> dict:
        """The variables that every program of this build is started with, whatever the model and the options, set over the caller's (a None removes one): the
        configured `env` (for a Vulkan build the queue it computes on: the copies from the RAM to the card are 24 GB/s on the universal queue and 8.8 on the
        compute-only one, RX 7900 XTX, 2026-12-29) and Mesa's selector of the launcher's GPU. overgear starts the other programs of a build (its checks) with
        these too, so that nothing is measured on another queue or another GPU than an engine of the launcher runs on."""
        env = dict(self.env)
        if self.vulkan_device_of is not None and "DRI_PRIME" not in env:
            selector = self.vulkan_device_of(self.gpu)
            if selector:
                env["DRI_PRIME"] = selector
        return env

    def architectures(self) -> frozenset | None:
        """The GGUF architectures this build reads, from the `architectures.txt` its build script wrote beside `bin/`
        (firemine/llama_arch.py), or None when that is not known: the build has no such file (one made before the list existed), or the
        file names nothing. Read again when the file changes."""
        return _listed(self.server_bin, "architectures.txt") or None

    def draft_architectures(self) -> frozenset | None:
        """The architectures of this build that draft among a draft vocabulary (the function of the same name)."""
        return draft_architectures(self.server_bin, self.patched)

    def has_cache(self) -> bool:
        """Whether a start of this build can have an expert cache: the matrix plans one for it, or its llama-server takes the flag."""
        return self.moe_cache or takes(self.server_bin, CACHE_FLAG)

    def check_options(self, options: dict) -> dict:
        out = super().check_options(options)
        if not self.patched:
            for key in ("draft_vocab", "expert_readahead", "short_ubatch"):  # an option that asks for nothing (null, false) is no request for the patch
                if out.get(key):
                    raise ValueError("%s needs firemine's patched build of llama.cpp, and %s is the build without patches" % (key, self.name))
        for key in ("moe_cache_mib", "moe_cache_cpu_share"):  # 0 asks for no cache, and for no share of its misses
            if out.get(key) and not self.has_cache():  # a server that does not know the flag would end at the start
                raise ValueError("%s is the expert cache's, which %s does not have: its llama-server (%s) does not take %s" % (key, self.name, self.server_bin, CACHE_FLAG))
        if out.get("short_ubatch"):
            steps = out["short_ubatch"].split(",")
            if not all(re.fullmatch(r"[1-9][0-9]{0,8}:[1-9][0-9]{0,8}", step) for step in steps):
                raise ValueError("short_ubatch is <step>:<cells>[,...], the tokens of a step and the most cells of the context in use for it")
            base = out.get("ubatch") or 512  # patch 0048 makes no context for a step that is not between -ub and -b
            if not all(base < int(step.split(":")[0]) <= LLAMA_BATCH for step in steps):
                raise ValueError("a step of short_ubatch is over the micro-batch, %d tokens here, and at most %d, llama-server's batch" % (base, LLAMA_BATCH))
        share = out.get("moe_cache_cpu_share")
        if share is not None and not 0.0 <= share <= 1.0:
            raise ValueError("moe_cache_cpu_share is a share of the misses, from 0 to 1")
        if out.get("prompt_cache_mib") is not None and out["prompt_cache_mib"] < 0:  # -1 is llama-server's "no limit": the host RAM is not unbounded
            raise ValueError("prompt_cache_mib is a size in MiB, 0 or more: 0 is no prompt cache")
        if out.get("load_mode") not in (None,) + LOAD_MODES:
            raise ValueError("load_mode must be one of %s" % ", ".join(LOAD_MODES))
        if out.get("draft_ubatch") and out.get("spec") == 0:  # a micro-batch for the draft context of a start that has none would be dropped
            raise ValueError("spec 0 asks for no drafts: it does not go with draft_ubatch")
        if out.get("drafter") not in (None,) + DRAFTERS:
            raise ValueError("drafter must be one of %s" % ", ".join(DRAFTERS))
        if out.get("drafter") in dflash2.KINDS and out.get("draft_vocab"):
            raise ValueError("draft_vocab is the MTP head's list of tokens: it does not go with drafter %s" % out["drafter"])
        if out.get("drafter") and out.get("spec") == 0:  # the row's memory is made for the drafter it names; no drafts would waste it
            raise ValueError("spec 0 asks for no drafts: it does not go with drafter %s" % out["drafter"])
        return out

    def plan_request(self, options: dict) -> dict:
        """The options that change the memory the matrix plans: the target's micro-batch (-ub), the draft context's, the layers whose experts stay on the host
        (--n-cpu-moe), the expert cache's size, the load mode and the prompt cache's size. A cache of 0 is a request too: no cache, and the row is the whole layers';
        a prompt cache of 0 is one that takes no RAM; 0 layers is a start that keeps no experts on the host, which the row refuses when the card cannot hold them.
        `spec` 0 is one as well, no drafts: the row has no drafter and counts none (a `spec` above 0 is a draft length, which changes no memory). `draft_cpu_moe` says
        where the experts of the drafter are."""
        keys = ("ubatch", "draft_ubatch", "cpu_moe_layers", "moe_cache_mib", "load_mode", "prompt_cache_mib", "draft_cpu_moe")
        return {**{key: options[key] for key in keys if options.get(key) is not None}, **({"spec": 0} if options.get("spec") == 0 else {})}

    def drafts_problem(self, options: dict, row: dict):
        """Why the drafts that a start asks for cannot be had, or None. `spec` above 0 is the draft length: the row of a GGUF that stores no MTP head and for which no
        drafter file fits has no drafter (`row["config"]["drafter"]`), and the flags of the MTP head's drafts, which `build_launch` writes for a `spec` and no drafter option, would
        make llama-server fail to load it or run without a head. No `spec`, or 0, asks for no drafts and is none of the problem's. `draft_vocab` is the MTP head's list of
        tokens: for a row that drafts with a drafter file (the default of a GGUF with no head) or with nothing (`spec` 0 among them) the option would be accepted and dropped, as
        if it did something. So would `draft_cpu_moe` for a drafter that has no experts."""
        drafter = row["config"].get("drafter")
        if options.get("spec") and not drafter:
            return ("spec %d asks for drafts, but nothing drafts for this GGUF: it stores no MTP head (<arch>.nextn_predict_layers is not above 0) and no drafter file fits it"
                    % options["spec"])
        if options.get("draft_cpu_moe") is not None and row["config"].get("draft_cpu_moe") is None:
            return "draft_cpu_moe is for the experts of a drafter file: %s" % ("the %s drafter of this start has none" % drafter if drafter else "this start has no drafter")
        if options.get("draft_vocab") and drafter != "mtp":
            nothing = "spec 0 asks for no drafts" if options.get("spec") == 0 else "the GGUF stores no MTP head and no drafter file fits it"
            return "draft_vocab is the MTP head's list of tokens: this start drafts with %s" % ("the %s drafter" % drafter if drafter else "nothing (%s)" % nothing)
        return None

    def draft_model(self, descriptor: dict, kind=None) -> tuple:
        """(drafter, problem) for the model: the drafter GGUF that fits it (of the kind `kind`, "dflash2" or "dspark", when it is given), found at each
        call so that a file added later is seen (firemine/dflash2.py), or None and why there is none."""
        return dflash2.find(descriptor, self.models_dir, kind)

    def drafter_of(self, descriptor: dict, options: dict):
        """What a start of the model with these options drafts with, as the matrix has it (`matrix._llama_drafting`): one of `DRAFTERS`, or None."""
        if options.get("spec") == 0:
            return None
        return options.get("drafter") or ("mtp" if descriptor.get("mtp") else (self.draft_model(descriptor)[0] or {}).get("kind"))

    def kv_type_for(self, descriptor: dict) -> str:
        """The K/V type that this engine gives a model: the configured one, or f16 when the model's heads cannot be packed in it (`kv_f16_only`). The size of a row (`App.decide`, matrix.py)
        and the command line (`build_launch`) both come from here, so they cannot differ."""
        return "f16" if kv_f16_only(descriptor) else self.kv_type

    def kv_bytes_for(self, descriptor: dict) -> float:
        """The bytes of one K/V value of a model on this engine."""
        return KV_TYPES[self.kv_type_for(descriptor)]

    def is_built(self) -> bool:
        return executable(self.server_bin)

    def needs(self) -> dict:
        return {"program": self.server_bin, "python": None, "requirements": []}

    def build_launch(self, model: dict, options: dict, port: int) -> LaunchSpec:
        layers = options.get("gpu_layers")
        argv = [self.server_bin, "--model", model["path"], "--host", LOOPBACK, "--port", str(port),
                "--alias", model["id"], "--offline", "-np", "1", "--jinja",
                "-ngl", "all" if layers is None else str(layers)]
        if options.get("max_context"):
            argv += ["-c", str(options["max_context"])]
        if options.get("ubatch"):
            # -ub: the physical batch. The compute buffers of a model with an indexer (qwen4exp) grow with it per context token, so the
            # matrix picks the largest that keeps the whole context on the card (matrix._llama_plan); prompts read slower with a smaller one
            argv += ["-ub", str(options["ubatch"])]
        kv_type = self.kv_type_for(model["descriptor"])
        if kv_type != "f16":  # a quantized KV cache needs flash attention
            argv += ["-fa", "on", "-ctk", kv_type, "-ctv", kv_type]
        if options.get("cpu_moe_layers"):
            argv += ["--n-cpu-moe", str(options["cpu_moe_layers"])]
        # The expert cache (docs/multi-engine.md, "The expert cache"): the VRAM its slots take, the share of its misses that the CPU computes,
        # how the host weights are loaded, and the threads that compute that share. Each only when asked for: llama-server's own defaults are
        # no cache, no share, `auto` (mmap) and every core
        if options.get("moe_cache_mib"):
            argv += [CACHE_FLAG, str(options["moe_cache_mib"])]
        if options.get("moe_cache_cpu_share"):
            argv += ["--moe-cache-cpu-share", "%g" % options["moe_cache_cpu_share"]]
        if options.get("load_mode"):
            argv += ["-lm", options["load_mode"]]
        if options.get("threads"):
            argv += ["-t", str(options["threads"])]
        if options.get("prompt_cache_mib") is not None:
            # -cram: the prompt cache, in MiB of host RAM (llama-server's own is 8192, and nothing else caps it). The matrix sets it when the pinned load
            # mode leaves the RAM too little for 8 GiB of it (a Nano start's entries were 165 MiB each, and 36 of them pass 6 GiB), and a start sets it
            # to 0 when its prompts never repeat: each request then no longer saves the idle slot's state, and `--cache-idle-slots` is off with it
            argv += ["-cram", str(options["prompt_cache_mib"])]
        if options.get("no_repack"):
            # -nr: llama.cpp repacks some host weights into a second copy in anonymous memory unless told not to. The matrix sets it
            # for a start whose host weights exceed the RAM (matrix.evaluate_llama, `disk_backed`): the file is mapped and the kernel
            # reads the pages that are not in RAM, a copy would be the RAM it has not got
            argv += ["-nr"]
        # The drafts: the MTP head (the default) or a drafter file, DFlash2 or DSpark. `spec` is the most tokens a step drafts; 0 or none is no drafts.
        drafter = options.get("drafter") or "mtp"
        if options.get("spec") and drafter in dflash2.KINDS:
            found, problem = self.draft_model(model["descriptor"], drafter)
            if found is None:  # the matrix refuses such a start first (bad_options); this is the file vanishing in between
                raise OSError("drafter %s asked for %s: %s" % (drafter, model["id"], problem))
            # The drafter keeps a window of K/V of its own, whatever the context (2048 positions of a DFlash2 one are 12 MB in F16): no -ctkd/-ctvd. It
            # loads whole on the GPU, but for the experts of one that has them (`draft_cpu_moe`). It needs no draft vocabulary and no MTP head
            # (llama.cpp does not load the MTP block for it). A longer --spec-draft-n-max than the drafter's block allows (`most_drafts`) is clamped by
            # llama.cpp, with a warning in its log.
            argv += ["--spec-type", "draft-" + drafter, "-md", found["path"], "-ngld", "all"] + (["-cmoed"] if options.get("draft_cpu_moe") else [])
            argv += ["--spec-draft-n-max", str(options["spec"])]
            if drafter == dflash2.DSPARK:
                # a draft ends at the first token that the drafter's own confidence head gives less than this; the engine's extra arguments, which come
                # after it, can say another (llama.cpp keeps the last of a repeated flag)
                argv += ["--spec-draft-p-min", DSPARK_P_MIN]
        elif options.get("spec"):
            argv += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(options["spec"])]
            # The MTP head keeps its own K/V, in F16 unless told otherwise: the matrix counts it in the target's type.
            # With q4_0 Qwen3.6-35B-A3B decoded 31% faster after a 15K-token prompt at a 234496 context, Qwen3.8-27B
            # 5.8% faster and in 737 MiB less at 262144 (docs/amd-rdna3.md).
            if kv_type != "f16":
                argv += ["-ctkd", kv_type, "-ctvd", kv_type]
        if options.get("spec") and options.get("draft_ubatch"):
            # the draft context's own micro-batch (llama.cpp: "use a smaller value to spare VRAM"; its default is the target's -ub). Its compute
            # buffers are about half of a Nano start's 6246 MiB at -ub 512 (docs/multi-engine.md, "The expert cache"); a context for no drafts has none
            argv += ["--spec-draft-n-ubatch", str(options["draft_ubatch"])]
        env_set = self.build_env()
        if options.get("spec") and drafter == "mtp" and options.get("draft_vocab"):
            # The drafts choose among the token ids of this list only (firemine/mtp_vocab, a firemine patch of llama.cpp):
            # a draft step reads that share of the LM head. Qwen3.6-35B-A3B decoded 8 to 16% faster, Qwen3.8-27B 26%.
            env_set["LLAMA_MTP_DRAFT_VOCAB_FILE"] = options["draft_vocab"]
        if options.get("expert_readahead") and "GGML_CPU_MOE_WILLNEED" not in env_set:
            # Patches 0037 and 0038 of llama.cpp (scripts/llama-patches): the CPU matmul of the experts asks the kernel (madvise WILLNEED,
            # 4 MiB steps) to read the slices of the experts a batch uses before the threads touch them, so that experts mapped from a disk
            # beyond the RAM are read in one queue and not by page faults, a few pages at a time; 0038 hints a layer's up, gate and down
            # projections together, from the first of the three. The values do not change, only when the pages are read.
            # The matrix sets it for a start that is `disk_backed` only (matrix.evaluate_llama): with the experts in RAM it would cost a
            # syscall per 4 MiB of every used slice, a token. DeepSeek-V4.1-Flash UD-IQ1_S at 524288 tokens, A-B-B-A: 3.5/3.8 -> 5.5/5.0 tok/s
            # (u2, 0037), then u5 +9.9 % with 0038.
            # The configured env wins, as for DRI_PRIME: a string is the user's value, null leaves the variable out.
            env_set["GGML_CPU_MOE_WILLNEED"] = "1"
        if options.get("short_ubatch") and "LLAMA_UBATCH_SHORT" not in env_set:
            env_set["LLAMA_UBATCH_SHORT"] = options["short_ubatch"]
        env = {key: value for key, value in {**os.environ, **env_set}.items() if value is not None}
        return LaunchSpec(argv + self.extra_args, env, os.path.dirname(self.server_bin) or ".", env_set=env_set)

    def is_ready(self, port: int, timeout: float = 1.0) -> bool:
        status, body = get_json(port, "/health", timeout)
        return status == 200 and isinstance(body, dict) and body.get("status") == "ok"

    def explain(self, lines: list) -> str | None:
        """llama-server ends with `invalid device: Vulkan0` when Vulkan shows it no card: no driver, or a card that this user may not open."""
        if any("invalid device: Vulkan" in line for line in lines):
            return (NO_DRIVER + ": install vulkan-radeon (Arch) or mesa-vulkan-drivers (Debian, Ubuntu, Fedora). If it is installed, this user may not use the card: "
                    "sudo usermod -aG render,video \"$USER\", then log out and in again")
        return None

    def describe(self) -> dict:
        return {**super().describe(), "binary": self.server_bin}
