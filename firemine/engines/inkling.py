"""strata-inkling adapter: upstream Strata's separate engine for Inkling-2-Mini (Thinking Machines' 26.4B looped MoE,
3.4B active; GGUF `general.architecture` `inkling2_loop`, or `inkling2` in Unsloth's older layout).

scripts/build-strata.sh builds upstream github.com/Niko1221/Strata at a pinned commit, with firemine's patches, into
~/.cache/firemine/strata (the checkout) and build-strata/ (`src/inkling2/strata-inkling`), together with the `strata`
engine of Qwen3.8-Flash-Next, which runs from the same checkout (firemine/engines/strata.py); nothing of it is stored here.
The engine is driven by upstream's Python server, `terminal/serve/server.py` of that checkout, run by the Strata venv's python:

    <python> <root>/terminal/serve/server.py --engine strata --config <state>/run/strata-inkling-<id>.json
        --port P --host 127.0.0.1 --no-api-key --offline

with `cwd = <root>/terminal/serve`. The run config holds what the server reads: the engine's exe, args and cwd, the
tokenizer directory, the served model name, the drafting choice, the GPU and the engine's own log (its stderr, where the
server reads the conversation cache's lines; without `log` the server sends it to /dev/null). `backend: hip` makes the server number the
GPU as HIP does (HIP_VISIBLE_DEVICES = gpu, as for the other AMD engines; without it, CUDA_VISIBLE_DEVICES in PCI order)
and read the card's memory and load from sysfs. The engine's own arguments are

    --native <gguf> [--max-context N] --parallel P --conversation-cache-mib M
        --draft dflash2 --draft-beam 1 --draft-adapt | --draft off

`--draft` is always explicit, and the config's `drafting` says the same: the server's own "auto" runs a three-minute
probe at the first start, and the launcher decides instead. The drafter is DFlash 2 (speculative drafting; Strata v0.2.23
made it Inkling's only drafter), on by default: the engine reads its weights from `dflash2.safetensors` beside the model, and
without that file the engine starts with `--draft off` and the matrix warns `no_drafter`. `--draft-beam 1` (one linear chain)
and `--draft-adapt` (drafting pauses while it does not pay) are what upstream's server passes itself; the launcher says them
so that the explicit `--draft` does not drop them (docs/multi-engine.md, Drafter).

The server reads the tokenizer from a directory with `tokenizer.hf.json` and `chat_template.jinja`, which the engine
writes from the GGUF (`strata-inkling --export-tokenizer <gguf> <dir>`; it reads the file's header and no GPU); the server
makes the rest of the directory itself at its first start. The launcher exports it once per model into
<state>/inkling-tokenizer/<model id>/, again when the model's files are newer.

Readiness (serve/server.py, GET /health): the port stays closed while the model loads (about a minute), then
{"service": "strata", "loaded": true, ...} answers 200, the same body as firemine's Strata.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess

from .base import LOOPBACK, EngineAdapter, LaunchSpec, executable, get_json

ARCH = "inkling2_loop"  # the run config's "arch": the server routes by it (serve/inkling_kind.py)
ARCHES = (ARCH, "inkling2")  # GGUF architectures the engine reads (the matrix's `architecture` gate)
DRAFTERS = ("dflash2", "off")
DRAFTER_FILE = "dflash2.safetensors"  # the name the engine looks for beside the model (ink_gguf_loader.h)
DRAFTER_ARGS = ["--draft", "dflash2", "--draft-beam", "1", "--draft-adapt"]  # upstream's server defaults (inkling_family)
EXPORTED = ("tokenizer.hf.json", "chat_template.jinja")  # what --export-tokenizer writes
EXPORT_TIMEOUT_S = 120


class InklingAdapter(EngineAdapter):
    name = "strata-inkling"
    OPTIONS = {"max_context": int, "gpu": int, "drafter": str}

    def __init__(self, exe: str, python: str, root: str, state_dir: str, extra_args=(), port_base: int = 18150,
                 env=None, drafter: str = "dflash2", parallel: int = 1, conversation_cache_mib: int = 8192):
        if drafter not in DRAFTERS:
            raise ValueError("strata_inkling drafter must be one of %s" % ", ".join(DRAFTERS))
        if isinstance(parallel, bool) or not isinstance(parallel, int) or not 1 <= parallel <= 64:
            raise ValueError("strata_inkling parallel must be a whole number from 1 to 64")
        if (isinstance(conversation_cache_mib, bool) or not isinstance(conversation_cache_mib, int)
                or not 0 <= conversation_cache_mib <= 1 << 20):
            raise ValueError("strata_inkling conversation_cache_mib must be a whole number of MiB from 0 (off) to 1048576")
        self.exe = exe
        self.python = python
        self.root = root  # upstream Strata's checkout
        self.state_dir = state_dir
        self.extra_args = list(extra_args)
        self.port_base = port_base
        self.drafter = drafter  # the configured drafter: dflash2 when its file is there, or off
        # the engine's request slots (`--parallel`): the server keeps one conversation per slot and sends each request to the
        # slot that holds the longest prefix of its prompt. 1 by default: with a coding agent's load, 4 slots took 19 % longer
        # in all, because slots other than 0 read prompts about 6 times slower while another slot works, and upstream's
        # router overwrites slot 0's conversation with any new long prompt (docs/multi-engine.md#strata-inkling)
        self.parallel = parallel
        # host RAM for the engine's conversation cache (firemine's patch 0004, `--conversation-cache-mib`, 0 = off): a
        # conversation that another prompt displaces from its slot is copied there and copied back when it continues, so
        # two agents (or an agent and a chat) take turns without reading their prompts again: a 30K-token
        # conversation takes about 0.75 GB and 30 ms to come back instead of 18 s (docs/multi-engine.md#strata-inkling)
        self.conversation_cache_mib = conversation_cache_mib
        # the engine's own variables: set on top of the launcher's environment, which the server hands on to the engine;
        # null removes one. Recorded with the launch, like the other engines'.
        self.env = dict(env or {})
        for key, value in self.env.items():
            if not isinstance(key, str) or not (value is None or isinstance(value, str)):
                raise ValueError("strata_inkling env: %r must map to a string or null" % key)

    @property
    def server(self) -> str:
        return os.path.join(self.root, "terminal", "serve", "server.py")

    def is_built(self) -> bool:
        return executable(self.exe) and executable(self.python) and os.path.isfile(self.server)

    def needs(self) -> dict:
        return {"program": self.exe, "python": self.python, "requirements": [os.path.join(self.root, "terminal", "requirements.txt")]}

    def check_options(self, options: dict) -> dict:
        out = super().check_options(options)
        if out.get("drafter") not in (None,) + DRAFTERS:
            raise ValueError("drafter must be one of %s" % ", ".join(DRAFTERS))
        return out

    # ------------------------------------------------------------ files beside the model

    @staticmethod
    def drafter_file(descriptor: dict):
        """The DFlash 2 weights beside an Inkling model (`dflash2.safetensors` in its directory, the one name the engine
        reads there), else None; any other model's directory is not looked at."""
        if descriptor.get("arch") not in ARCHES:
            return None
        path = os.path.join(os.path.dirname(descriptor["path"]), DRAFTER_FILE)
        return path if os.path.isfile(path) else None

    def tokenizer_dir(self, model_id: str) -> str:
        return os.path.join(self.state_dir, "inkling-tokenizer", model_id)

    def ensure_tokenizer(self, model: dict) -> str:
        """The model's exported tokenizer directory: made by the engine when `tokenizer.hf.json` or `chat_template.jinja`
        is missing or older than the model's files, in a new directory that replaces the old one (the server's own files
        in it are made again at the next start). An engine that fails stops the start (an OSError the Control Center
        reports as a launch failure)."""
        directory = self.tokenizer_dir(model["id"])
        files = (model.get("descriptor") or {}).get("files") or [model["path"]]
        try:
            newest = max(os.path.getmtime(path) for path in files)
            if all(os.path.getmtime(os.path.join(directory, name)) >= newest for name in EXPORTED):
                return directory
        except OSError:
            pass  # missing, or the model's files cannot be read: the export says which
        fresh = directory + ".new"
        shutil.rmtree(fresh, ignore_errors=True)
        os.makedirs(fresh)
        env, _ = self.environment()
        try:
            done = subprocess.run([self.exe, "--export-tokenizer", model["path"], fresh], capture_output=True, text=True,
                                  errors="replace", timeout=EXPORT_TIMEOUT_S, env=env, cwd=os.path.dirname(self.exe) or ".",
                                  stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as error:
            shutil.rmtree(fresh, ignore_errors=True)
            raise OSError("%s --export-tokenizer did not run: %s" % (self.exe, getattr(error, "strerror", None) or error)) from error
        missing = [name for name in EXPORTED if not os.path.isfile(os.path.join(fresh, name))]
        if done.returncode != 0 or missing:
            shutil.rmtree(fresh, ignore_errors=True)
            lines = [line for line in (done.stderr or done.stdout or "").strip().splitlines() if line.strip()]
            raise OSError("strata-inkling --export-tokenizer failed on %s (exit %d%s): %s"
                          % (model["path"], done.returncode, ", no " + " or ".join(missing) if missing else "",
                             lines[-1] if lines else "no output"))
        shutil.rmtree(directory, ignore_errors=True)
        os.replace(fresh, directory)
        return directory

    # ------------------------------------------------------------ launch

    def environment(self) -> tuple:
        """(the process environment, the config's variables as set: null removes one)."""
        env_set = dict(self.env)
        return {key: value for key, value in {**os.environ, **env_set}.items() if value is not None}, env_set

    def chosen_drafter(self, descriptor: dict, options: dict) -> tuple:
        """("dflash2", file) when the drafter is asked for and its file is beside the model, else ("off", None)."""
        file = self.drafter_file(descriptor)
        if (options.get("drafter") or self.drafter) == "dflash2" and file:
            return "dflash2", file
        return "off", None

    def engine_args(self, descriptor: dict, options: dict) -> list:
        drafting, _ = self.chosen_drafter(descriptor, options)
        args = ["--native", descriptor["path"]]
        if options.get("max_context"):
            args += ["--max-context", str(options["max_context"])]
        draft = DRAFTER_ARGS if drafting == "dflash2" else ["--draft", "off"]
        # 0 is the engine's own default (off): the flag is left out then, so an engine built without patch 0004 (an overgear
        # variant of an older base) starts too
        cache = ["--conversation-cache-mib", str(self.conversation_cache_mib)] if self.conversation_cache_mib else []
        return args + ["--parallel", str(self.parallel), *cache, *draft] + self.extra_args

    def run_config(self, model: dict, options: dict) -> dict:
        descriptor = model["descriptor"]
        exe = os.path.abspath(self.exe)
        return {"exe": exe, "arch": ARCH, "backend": "hip", "args": self.engine_args(descriptor, options),
                "cwd": os.path.dirname(exe), "tokenizer": self.ensure_tokenizer(model), "model_name": model["id"],
                "drafting": self.chosen_drafter(descriptor, options)[0], "host": LOOPBACK, "gpu": options.get("gpu", 0),
                "log": os.path.join(self.state_dir, "logs", "strata-inkling-engine-%s.log" % model["id"])}

    def config_path(self, model_id: str) -> str:
        return os.path.join(self.state_dir, "run", "strata-inkling-%s.json" % model_id)

    def build_launch(self, model: dict, options: dict, port: int) -> LaunchSpec:
        path = self.config_path(model["id"])
        config = self.run_config(model, options)  # exports the tokenizer first when it is not there yet
        argv = [self.python, self.server, "--engine", "strata", "--config", path, "--port", str(port),
                "--host", LOOPBACK, "--no-api-key", "--offline"]
        env, env_set = self.environment()
        return LaunchSpec(argv, env, os.path.dirname(self.server), {path: json.dumps(config, indent=1) + "\n"},
                          env_set=env_set)

    def is_ready(self, port: int, timeout: float = 1.0) -> bool:
        status, body = get_json(port, "/health", timeout)
        return (status == 200 and isinstance(body, dict) and body.get("service") == "strata"
                and body.get("loaded") is True)

    def describe(self) -> dict:
        return {**super().describe(), "binary": self.exe, "python": self.python, "root": self.root,
                "drafter": self.drafter, "conversation_cache_mib": self.conversation_cache_mib}
