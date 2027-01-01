"""strata-nemochonk adapter: Strata's native engine for Mistral 5 Nano (GGUF architecture `nemochonk`), driven by upstream's Python server.

The engine is not in upstream Strata: it is pull request #10138 of the fork RubenTorney/Strata, which scripts/build-strata-nemochonk.sh
fetches at a reviewed commit into ~/.cache/firemine/strata-nemochonk (the checkout) and builds into build-strata-nemochonk/
(`strata-nemochonk`). It reads the model's GGUF as it is, with no preparation beside it: it keeps the dense weights, the K/V cache of the whole
context and as many experts a layer as the card holds beside them in VRAM, and every expert in anonymous RAM (docs/multi-engine.md,
"strata-nemochonk"; firemine/matrix.py `evaluate_strata_nemochonk`). It is started the way strata-q4's is

    <python> <root>/terminal/serve/server.py --engine strata --config <state>/run/strata-nemochonk-<id>.json
        --port P --host 127.0.0.1 --no-api-key --offline          (cwd = <root>)

with the Python environment of strata-q4 (the checkout's requirements are byte-identical to v0.2.31's: scripts/build-strata-nemochonk.sh makes
none) and a run config that follows the security review of the server (scripts/strata-nemochonk-patches/README.md, "How the engine is run"):

* `exe` is the absolute path of `strata-nemochonk` (not a `component:` reference, not a file named `strata`), `arch` is `nemochonk`, `backend`
  `hip`, `host` loopback, `gpu` the card (without it the server rewrites the config at its start and runs a probe program), `tokenizer` a
  directory under the launcher's state directory (the server writes the five tokenizer files there from the GGUF's metadata when they are
  missing, never beside the model), and there is no `vision`, `images`, `mcp_servers` or `before_load` key;
* `--offline` always, never `--slot-save-path` and never `--mmproj` (without a projector every picture is refused before any file is read);
* an explicit `--expert-profile`: the engine's default, `auto`, reads and writes `<model>.eprof` beside the model, which changes which experts
  go to the card at the next start, so a start passes `off`, or the file under the state directory that its option names, and `auto` is refused.

The engine's own start (`--serve`, which the server adds) takes the model's first shard (it finds the others), the context (`--ctx`: its own
default is 8192, so a start always passes one), the K/V cache type, the prefill chunk, the VRAM it leaves free, the CPU threads of the experts it
computes on the CPU, and the drafter: `--mtp 1 --mtp-depth N` (the model's own MTP block; `spec` is N, 0 is no drafts) with `--draft-vocab FILE` when drafts are on and the matrix's row
has a list of token ids for the model's tokenizer (firemine/mtp_vocab; the draft head then multiplies by those rows of the output matrix only, which the row counts in the card's memory). The effort words of the
chat template are the engine's own (`reasoning_effort`: low, high, max, none): the proxy maps Claude Code's (firemine/proxy.py). The configuration's `extra_args` follow all of these,
and the engine takes the last of a repeated option; a draft depth among them is read as the configured one (`configured_drafts`) and written once, so that the `spec` a start asks for is what runs.
Readiness is upstream's, as for strata: GET /health says {"service": "strata", "loaded": true}.

What patch 0003 adds is off until the configuration's `extra_args` ask for it: `--elastic 1 --kv-init N` (the experts use the VRAM that the context does not fill yet and give it back as it grows; the matrix's
row plans for the full context, so its slots are the least that such a start has), `--expert-heat N` and `--mtp-min-p P`. `--step-times` and `--expert-trace` are overgear's, for an arm.

A request that names no temperature is greedy: the server knows the sampling of the model cards of other architectures and none for this one (`MODEL_CARD_SAMPLING`, server_parts/http_api.py). The configuration's
`sampling` is what such a request gets instead, as the run config's block of that name, over which the request's own fields win (`sampling_defaults_from_config`).
"""
from __future__ import annotations

import json
import os

from .base import LOOPBACK, EngineAdapter, LaunchSpec, MemoryGuard, executable, get_json

ARCH = "nemochonk"  # the run config's "arch": the server routes by it (serve/nemochonk_kind.py)
KV_TYPES = ("bf16", "q8_0", "q4_0")  # --kv (nc_main.cpp:784-794); the bytes of each are in matrix._nc_kv_row_bytes
SPEC_MAX = 5  # --mtp-depth: 1 to 5 draft steps (nc_engine.hpp mtp_depth); 0 is no drafts
SPEC_DEFAULT = 3  # the engine's own depth, for `--mtp 1` alone
EXPERT_PROFILE_OFF = "off"
# What `sampling` may hold, with the values that the server takes: it does not start with another one. No `seed`: one number for all the requests would give them all the same draws.
SAMPLING = {"temperature": lambda value: value >= 0, "top_p": lambda value: 0 < value <= 1, "min_p": lambda value: 0 <= value <= 1, "top_k": lambda value: value in range(1, 65)}
# What the engine does with GPU memory and the RAM: no variable of its own is set (the server sets HIP_VISIBLE_DEVICES from the config's `gpu`).
# STRATA_HIP_MAPPED_COHERENT and the engine's other tuning switches (STRATA_NC_*) were not measured here. The engine inherits the launcher's whole environment (the run config's `env`
# is applied over it), so the two variables that `REFUSED_ENV` forbids outright are removed from what it inherits (a null removes one).
ENV = {"STRATA_NC_PIN_COLD": None, "STRATA_NC_COLD_STAGE_MIB": None}
# The engine's environment variables that the static review of the fork's newer head (0f163593; README "How the engine is run", conditions 8 and 9)
# forbids, with its reason. The pinned commit reads none of them (the review): the conditions hold now so that a pin that moves does not turn them on.
# `STRATA_PCIE_COLD_PREFILL` may be set to `0` only (`refused_env`): until a measurement adopts the GPU prefill of cold experts, that is the reviewed path.
PCIE_COLD_PREFILL = "STRATA_PCIE_COLD_PREFILL"
REFUSED_ENV = {
    "STRATA_NC_PIN_COLD": "it page-locks every host expert arena, 46 GiB of the machine's 59.9 GiB, for the life of the engine (README, condition 8)",
    "STRATA_NC_COLD_STAGE_MIB": "it allocates up to about 25 GiB of pinned RAM for the staging of cold experts before the card's part is checked (README, condition 8)",
    PCIE_COLD_PREFILL: "any value but 0 turns on the GPU prefill of cold experts, a code path that never ran on this machine and other arithmetic for the prefill chunks of 512 tokens or "
                       "more, until a measurement adopts it (README, condition 9)",
}
# the start's memory guard (supervisor, while `starting`): the engine holds 44.6 to 46.2 GiB of the experts as anonymous memory, as strata-q4's
# resident mode does, so the supervisor stops it when MemAvailable falls under 2560 MiB or the swap grows by 2 GiB while it loads, as for that
# mode (firemine/engines/strata_q4.py GUARD_*), and drops the page cache of the model's files before it starts
GUARD_MIN_AVAILABLE_MIB = 2560
GUARD_MAX_SWAP_GROWTH_MIB = 2048
GUARD_INTERVAL_S = 2.0
# The engine's flags that the configuration's `extra_args` may not carry, by exact spelling (the engine compares each word with `==`, nc_main.cpp:754-817; a `--flag=value` is
# read as the flag): the conditions of scripts/strata-nemochonk-patches/README.md ("How the engine is run") that a flag would undo, and the modes in which the engine does not
# serve. The engine takes the last of a repeated option, and `extra_args` come after the adapter's own words, so a word here would win over what the launcher decided.
REFUSED_FLAGS = {
    "--expert-profile": "it is the adapter's own: the engine's default, `auto`, reads and writes `<model>.eprof` beside the model, which makes a run depend on the runs before it (README, condition 4)",
    "--mmproj": "a projector lets any local client have a file read as a picture (README, condition 2)",
    "--image": "it reads a file as a picture (README, condition 2)",
    "--slot-save-path": "session files stay disabled (README, condition 2)",
    "--port": "it opens the engine's own HTTP server: the launcher drives the engine through the Python server and a pipe",
    "--host": "it is the engine's own HTTP server's address: the launcher puts no port on the engine",
    "--served-model-name": "it names the model of the engine's own HTTP server, which the launcher does not use",
    "--serve": "the Python server adds it: the engine's pipe protocol is its start",
    "--dump-taps": "it makes the engine write a directory of its own and is the numerics' (`overgear.ncnumerics`)",
    "--dump-all": "it makes the engine write every position of a prompt into the directory of `--dump-taps` (patch 0001)",
    "--force": "it makes the engine decode tokens that are given and write its distribution at each step into the directory of `--dump-taps` (patch 0001)",
    "--dump-list": "it makes the engine run the items of a file, write their distributions into the directory of `--dump-taps` and exit, which is the numerics' (`overgear.ncnumerics`)",
    "--ids": "it makes the engine run one prompt and exit",
    "--chat": "it makes the engine run one prompt and exit",
    "--prompt": "it makes the engine run one prompt and exit",
    "--system": "it is the prompt of a one-shot run, not of the server",
    "--gen": "it is the length of a one-shot run, not of the server",
    "--bench": "it makes the engine run its benchmark and exit",
    "--pp": "it is a size of the engine's benchmark",
    "--tg": "it is a size of the engine's benchmark",
    "--repeats": "it is a size of the engine's benchmark",
    "--info": "it makes the engine print the model's header and exit",
    "--help": "it makes the engine print its usage and exit",
    "-h": "it makes the engine print its usage and exit",
    "--version": "it makes the engine print its version and exit",
    "--model": "the model is the registered one: the adapter passes its first shard",
    "--mtp-dir": "it names another file for the drafter: the drafter is the model's own MTP block",
    "--mtp-gguf": "it names another file for the drafter: the drafter is the model's own MTP block",
}


def refused_env(name: str, value) -> str | None:
    """Why the variable `name` set to `value` may not be in the engine's environment (`REFUSED_ENV`), None when it may: any other variable, a null (it removes the variable), and
    `STRATA_PCIE_COLD_PREFILL` set to `"0"`."""
    why = REFUSED_ENV.get(name)
    if why is None or value is None or (name == PCIE_COLD_PREFILL and value == "0"):
        return None
    return why


def refused_flag(word: str) -> str | None:
    """Why `word` (an engine flag, or `--flag=value`) may not be among the configuration's `extra_args` of this engine, None when it may (`REFUSED_FLAGS`)."""
    return REFUSED_FLAGS.get(word.split("=", 1)[0] if word.startswith("--") else word)


def check_extra_args(words) -> list:
    """`words` as a list of the configuration's `extra_args`, after the check that none is a refused flag (`refused_flag`): ValueError naming the word and why."""
    for word in words:
        why = refused_flag(word) if isinstance(word, str) else None
        if why:
            raise ValueError("strata_nemochonk extra_args: %s is refused: %s" % (word, why))
    return list(words)


def check_sampling(sampling: dict) -> dict:
    """`sampling`, what a request gets for the settings that it does not name, after the check that the server takes each of them: ValueError naming the first that it does not."""
    for key, value in sampling.items():
        if key not in SAMPLING:
            raise ValueError("strata_nemochonk sampling: %r is none of %s" % (key, ", ".join(SAMPLING)))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not SAMPLING[key](value):
            raise ValueError("strata_nemochonk sampling: %s cannot be %r" % (key, value))
    return dict(sampling)


def configured_drafts(words: list, spec: int) -> tuple:
    """(the draft depth that the configuration makes, `words` without the flags that say it): what the engine would make of the configuration's `spec` followed by its `extra_args`
    (`words`), of which it takes the last `--mtp` and the last `--mtp-depth`. The adapter writes that depth itself, once, unless the start asks for another: left among the
    words, which come last, it won over the `spec` of a start, which was planned and recorded at one depth and drafted at the other."""
    on, depth, rest, left = spec > 0, spec or SPEC_DEFAULT, [], iter(words)
    for word in left:
        if word not in ("--mtp", "--mtp-depth"):
            rest.append(word)
            continue
        value, most = str(next(left, None)), 1 if word == "--mtp" else SPEC_MAX
        if value not in map(str, range(most + 1)):
            raise ValueError("strata_nemochonk extra_args: %s takes a whole number from 0 (no drafts) to %d, not %s" % (word, most, value))
        if word == "--mtp":
            on = value == "1"
        else:
            depth = int(value)
    return depth if on else 0, rest


class StrataNemochonkAdapter(EngineAdapter):
    name = "strata-nemochonk"
    POSITIVE = ("max_context", "cpu_threads", "chunk")
    OPTIONS = {"max_context": int, "spec": int, "cpu_threads": int, "chunk": int, "expert_profile": str}
    # `kv`, `vram_reserve_mib` and `gpu` come from the matrix's row only (a start option cannot set them): the cache type is the configuration's,
    # the reserve is the engine's own 384 MiB (the desktop's use comes off the card in the row's arithmetic: the engine sizes its slots from the VRAM
    # that is free when it starts), or `display_reserve_mib` when a display is on the card and the card's use cannot be read, and the card is the launcher's

    def __init__(self, exe: str, python: str, root: str, state_dir: str, extra_args=(), port_base: int = 18190, env=None,
                 kv_type: str = "q4_0", cpu_threads: int = 12, spec: int = SPEC_DEFAULT, sampling=None):
        if kv_type not in KV_TYPES:
            raise ValueError("strata_nemochonk kv_type must be one of %s" % ", ".join(KV_TYPES))
        if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
            raise ValueError("strata_nemochonk cpu_threads must be a whole number of threads, at least 1")
        if isinstance(spec, bool) or not isinstance(spec, int) or not 0 <= spec <= SPEC_MAX:
            raise ValueError("strata_nemochonk spec must be a whole number from 0 (no drafts) to %d" % SPEC_MAX)
        self.exe = exe
        self.python = python  # the virtual environment of strata-q4: the checkout's requirements are the same
        self.root = root  # the fork's checkout at the reviewed pin (scripts/build-strata-nemochonk.sh)
        self.state_dir = state_dir
        self.extra_args = check_extra_args(extra_args)  # after the launcher's flags: the engine takes the last of a repeated option, so none may undo a condition (`REFUSED_FLAGS`)
        self.port_base = port_base
        # the engine's own variables: set over ENV, in the run config, which the server hands on to the engine. A null removes one, as for the
        # other engines: it is left out of the run config and out of the server's own environment, which the engine inherits
        self.env = dict(env or {})
        for key, value in self.env.items():
            if not isinstance(key, str) or not (value is None or isinstance(value, str)):
                raise ValueError("strata_nemochonk env: %r must map to a string or null" % key)
            why = refused_env(key, value)
            if why:
                raise ValueError("strata_nemochonk env: %s is refused: %s" % (key, why))
        self.kv_type = kv_type  # --kv: q4_0 holds 1,048,576 tokens of Nano's 8 attention layers and the MTP block's in 4.8 GiB
        self.cpu_threads = cpu_threads  # --cpu-threads: the threads that compute the experts that are not in a VRAM slot
        # --mtp-depth: 3 draft tokens (the engine's own default, which its benchmarks of 2026-12-18 used), or the depth that `extra_args` hold; `_words` is what is left of them
        self.spec, self._words = configured_drafts(self.extra_args, spec)
        self.sampling = check_sampling(sampling or {})  # nothing: a request that names no temperature is greedy

    @property
    def server(self) -> str:
        return os.path.join(self.root, "terminal", "serve", "server.py")

    def is_built(self) -> bool:
        return executable(self.exe) and executable(self.python) and os.path.isfile(self.server)

    def needs(self) -> dict:
        return {"program": self.exe, "python": self.python, "requirements": [os.path.join(self.root, "terminal", "requirements.txt")]}

    # ------------------------------------------------------------ options

    def check_options(self, options: dict) -> dict:
        out = super().check_options(options)
        if "spec" in out and not 0 <= out["spec"] <= SPEC_MAX:
            raise ValueError("spec must be a whole number from 0 (no drafts) to %d" % SPEC_MAX)
        if out.get("expert_profile") is not None:
            self.check_expert_profile(out["expert_profile"])
        return out

    def check_expert_profile(self, profile: str) -> None:
        """ValueError unless `profile` is `off` or an absolute path under the launcher's state directory: the engine writes the file when it stops and reads it at the next start, so
        a path beside the model (the engine's own default, `auto`, is one) writes into `models/` and makes a run depend on the runs before it (README, condition 4)."""
        state = os.path.realpath(self.state_dir)
        if profile != EXPERT_PROFILE_OFF and not (os.path.isabs(profile) and os.path.commonpath([os.path.realpath(profile), state]) == state and os.path.realpath(profile) != state):
            raise ValueError("expert_profile must be %r or an absolute path under the launcher's state directory %s: the engine's own default, 'auto', writes a file beside the model"
                             % (EXPERT_PROFILE_OFF, self.state_dir))

    def plan_request(self, options: dict) -> dict:
        """The start options that change what the matrix plans for the card (the drafts' memory and the chunk's buffers): the row is made again for them."""
        return {key: options[key] for key in ("spec", "chunk") if options.get(key) is not None}

    # ------------------------------------------------------------ launch

    def engine_args(self, model: dict, options: dict) -> list:
        """The engine's arguments after `--serve` (the server adds it): the whole of what a start decides."""
        context = options.get("max_context")
        if not context:  # the engine's own default is 8192 tokens
            raise ValueError("a strata-nemochonk start needs the matrix's max_context")
        spec = self.spec if options.get("spec") is None else options["spec"]
        reserve = options.get("vram_reserve_mib")
        # No expert profile unless the start names its file. The engine writes there which experts it used most when it stops, and puts those on the card first when it starts: nobody has
        # measured that on the engine as it is, and every speed of this start that overgear judged was made without (docs/amd-rdna3.md, "What would make the models faster here").
        args = ["--model", model["descriptor"]["path"], "--ctx", str(context), "--kv", options.get("kv") or self.kv_type,
                "--cpu-threads", str(options.get("cpu_threads") or self.cpu_threads), "--expert-profile", options.get("expert_profile") or EXPERT_PROFILE_OFF]
        if options.get("chunk"):
            args += ["--chunk", str(options["chunk"])]
        if reserve:
            args += ["--vram-reserve-gb", "%.4f" % (reserve / 1024.0)]
        args += ["--mtp", "1", "--mtp-depth", str(spec)] if spec else ["--mtp", "0"]
        if spec and options.get("draft_vocab"):  # the ids the drafts choose among (patch 0003): the row's list for this model's tokenizer, which the matrix counts in the card's memory
            args += ["--draft-vocab", options["draft_vocab"]]
        return args + self._words

    def engine_env(self) -> dict:
        """The variables the run config sets: ENV under the config's `env`, a null removing one."""
        return {key: value for key, value in {**ENV, **self.env}.items() if value is not None}

    def run_config(self, model: dict, options: dict) -> dict:
        return {"exe": os.path.abspath(self.exe), "args": self.engine_args(model, options), "cwd": self.root,
                "tokenizer": os.path.join(self.state_dir, "run", "nemochonk-tokenizer-%s" % model["id"]), "model_name": model["id"],
                "host": LOOPBACK, "gpu": options.get("gpu", 0), "backend": "hip", "arch": ARCH, "env": self.engine_env(),
                "log": os.path.join(self.state_dir, "logs", "strata-nemochonk-engine-%s.log" % model["id"]),
                **({"sampling": self.sampling} if self.sampling else {})}

    def config_path(self, model_id: str) -> str:
        return os.path.join(self.state_dir, "run", "strata-nemochonk-%s.json" % model_id)

    def build_launch(self, model: dict, options: dict, port: int) -> LaunchSpec:
        path = self.config_path(model["id"])
        config = self.run_config(model, options)
        argv = [self.python, self.server, "--engine", "strata", "--config", path, "--port", str(port),
                "--host", LOOPBACK, "--no-api-key", "--offline"]
        profile = options.get("expert_profile")
        if profile not in (None, EXPERT_PROFILE_OFF):
            os.makedirs(os.path.dirname(profile), exist_ok=True)  # the engine makes no folder, and says nothing when it cannot open the file: it would write none, at every stop
        removed = {key for key, value in {**ENV, **self.env}.items() if value is None}
        env = {key: value for key, value in os.environ.items() if key not in removed}
        return LaunchSpec(argv, env, self.root, {path: json.dumps(config, indent=1) + "\n"}, env_set=dict(self.env),
                          drop_cache=list(model["descriptor"].get("files") or [model["descriptor"]["path"]]),
                          memory_guard=MemoryGuard(GUARD_MIN_AVAILABLE_MIB, GUARD_MAX_SWAP_GROWTH_MIB, GUARD_INTERVAL_S))

    def is_ready(self, port: int, timeout: float = 1.0) -> bool:
        status, body = get_json(port, "/health", timeout)
        return (status == 200 and isinstance(body, dict) and body.get("service") == "strata"
                and body.get("loaded") is True)

    def describe(self) -> dict:
        return {**super().describe(), "binary": self.exe, "python": self.python, "root": self.root, "kv_type": self.kv_type,
                "cpu_threads": self.cpu_threads, "spec": self.spec, "sampling": self.sampling}
