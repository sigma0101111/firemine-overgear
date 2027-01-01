"""Launcher configuration.

Precedence: command line > FIREMINE_* environment > ~/.config/firemine/config.json > defaults.
User data lives outside the repository: ~/.local/share/firemine (registry, bench results, Strata
venv and packs) and ~/.local/state/firemine (logs, run files, generated engine configs).

A launcher reads the file once, when it starts, but for one key: the brain, which `brain` reads again at each use. A program
changes the file with `write`. What one start changes for itself alone is a `config_patch`, laid over the loaded configuration
(`patch_config`).
"""
from __future__ import annotations

import contextlib
import copy
import fcntl
import json
import os
import stat

from .jsonstore import beside, keep_good

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


class ConfigError(ValueError):
    pass


def _home() -> str:
    return os.path.expanduser("~")


def _xdg(variable: str, fallback: str) -> str:
    return os.environ.get(variable) or os.path.join(_home(), fallback)


def defaults() -> dict:
    data_dir = os.path.join(_xdg("XDG_DATA_HOME", ".local/share"), "firemine")
    strata_root = os.path.join(_xdg("XDG_CACHE_HOME", ".cache"), "firemine", "strata")  # upstream Strata at its pin
    return {
        "host": "127.0.0.1",
        "port": 8080,
        "api_key": None,
        "api_key_file": None,
        "allowed_hosts": [],
        "data_dir": data_dir,
        "state_dir": os.path.join(_xdg("XDG_STATE_HOME", ".local/state"), "firemine"),
        "repo_root": REPO_ROOT,
        # where the model files are kept: llama.cpp looks here, and in the folders directly inside, for a drafter file when the
        # model's own folder holds none (docs/multi-engine.md, "DFlash2 drafter")
        "models_dir": os.path.join(REPO_ROOT, "models"),
        "rocm_path": "/opt/rocm",
        "gpu": 0,
        "engine_start_timeout_s": 1800.0,
        "engine_stop_grace_s": 15.0,
        # Strata, upstream's engine for Qwen3.8-Flash-Next (scripts/build-strata.sh): its binary, the Strata venv's python that
        # runs upstream's server from `root` (the pinned checkout outside the repository, with firemine's patches), and the
        # files that stay in this repository for now: the expert profiles (`profile_dir`) and the hipBLASLt tables
        # (`tuning_dir`). `mtp_dir` and `dflash2_dir` hold the drafters made by engines/strata/tools. `vision` "cpu" reads pictures
        # with the reader `vision_exe` on the CPU when one mmproj-*.gguf sits beside the model, each at most `vision_max_tokens`
        # tokens; "off" leaves them out.
        "strata": {"exe": os.path.join(REPO_ROOT, "build-strata", "strata"),
                   "python": os.path.join(data_dir, "venv-strata", "bin", "python"),
                   "root": strata_root,
                   "profile_dir": os.path.join(REPO_ROOT, "engines", "strata", "data"),
                   "tuning_dir": os.path.join(REPO_ROOT, "engines", "strata", "tools", "hip"),
                   "mtp_dir": os.path.join(data_dir, "strata", "mtp", "rt"),
                   "drafter": "auto", "dflash2_dir": os.path.join(data_dir, "strata", "dflash2"),
                   "kv_type": "int8", "pcie_frac": None, "extra_args": [], "env": {}, "port_base": 18095,
                   "vision": "cpu", "vision_exe": os.path.join(REPO_ROOT, "build-strata", "vision", "bin", "strata-vision"),
                   "vision_max_tokens": 1024},
        # strata-inkling, upstream Strata's separate engine for Inkling-2-Mini: built by the same scripts/build-strata.sh from
        # the same checkout (`root`) as `strata`. The drafter is DFlash 2, on: on the RX 7900 XTX it gave the same answers as
        # --draft off and code 152, an edit 141, counting 192 tok/s against about 101 without it, Italian prose 7 % slower
        # (docs/amd-rdna3.md, upstream v0.2.23). It needs dflash2.safetensors beside the model; "off" turns it off.
        "strata_inkling": {"exe": os.path.join(REPO_ROOT, "build-strata", "src", "inkling2", "strata-inkling"),
                           "python": os.path.join(data_dir, "venv-strata", "bin", "python"),
                           "root": strata_root,
                           "drafter": "dflash2", "parallel": 1, "conversation_cache_mib": 8192, "extra_args": [], "env": {},
                           "port_base": 18150},
        # strata-q4, upstream Strata v0.2.31 built for Qwen4-35B-A3B (`-DSTRATA_GEOMETRY=q4_lite`, scripts/build-strata-q4.sh): its own
        # checkout `root` (a pin of its own, no firemine patches), binary and venv, apart from `strata`'s and `strata_inkling`'s. The
        # files it reads are made beside each model by scripts/strata-q4-prep.sh. `kv_type` q4_0 and `kv_resident_cells` 32768 (K/V
        # streaming) hold the 524288-token context in 2.8 GiB of pinned RAM and 0.2 GiB of VRAM; `spec` is the MTP drafter's verify
        # window: 4 gave Qwen4-35B-A3B UD-Q3_K_XL 161 tok/s on English and 133 on Italian at 524288 tokens (docs/amd-rdna3.md).
        # `dflash2_spec` is the DFlash2 drafter's (start option `drafter dflash2`): 8 tokens a block gave code on the Q8 166 tok/s, 4 gave 146.
        "strata_q4": {"exe": os.path.join(REPO_ROOT, "build-strata-q4", "strata"),
                      "python": os.path.join(data_dir, "venv-strata-q4", "bin", "python"),
                      "root": os.path.join(_xdg("XDG_CACHE_HOME", ".cache"), "firemine", "strata-q4"),
                      "kv_type": "q4_0", "kv_resident_cells": 32768, "spec": 4, "dflash2_spec": 8, "extra_args": [], "env": {},
                      "port_base": 18160},
        # strata-nemochonk, Strata's native engine for Mistral 5 Nano (pull request 10138 of the fork RubenTorney/Strata, built by
        # scripts/build-strata-nemochonk.sh at a pin whose reading is recorded in scripts/strata-nemochonk-patches/README.md): its own
        # checkout `root` and binary, and the Python environment of strata-q4 (the checkout's requirements are the same as v0.2.31's).
        # It needs nothing prepared beside the model. `kv_type` q4_0 holds 1,048,576 tokens of K/V in 4.8 GiB of VRAM; `cpu_threads` 12
        # computes the experts that are not in a VRAM slot (16 and 8 were not faster); `spec` is the MTP draft depth, 0 is no drafts: 3
        # (the engine's own default) gave Mistral 5 Nano MXFP4_MOE 83 to 92 tok/s at 1,048,576 tokens, 72 to 77 without (docs/amd-rdna3.md).
        # `sampling` is what a request that names no temperature gets, {} for greedy (docs/multi-engine.md, "The default sampling").
        "strata_nemochonk": {"exe": os.path.join(REPO_ROOT, "build-strata-nemochonk", "strata-nemochonk"),
                             "python": os.path.join(data_dir, "venv-strata-q4", "bin", "python"),
                             "root": os.path.join(_xdg("XDG_CACHE_HOME", ".cache"), "firemine", "strata-nemochonk"),
                             "kv_type": "q4_0", "cpu_threads": 12, "spec": 3, "sampling": {}, "extra_args": [], "env": {}, "port_base": 18190},
        # llama.cpp builds. `env` is added to the engine's environment. Vulkan computes on
        # the GPU's universal queue instead of a compute-only one: on the RX 7900 XTX (RADV) Qwen3.6-35B-A3B decoded
        # 17% faster with the same answers, Qwen3.8-27B 1% slower (docs/amd-rdna3.md). The desktop shares that queue
        # when the monitor is on this GPU. The first pair is the pinned build with firemine's patches (scripts/build-llama.sh),
        # `patched`; the second is llama.cpp b13448 without a patch (scripts/build-llama-next.sh), for the architectures the first does
        # not read: it `defer_to`s the first, so that a model the first reads keeps its patches (the K/V cache of the new pair is q4_0, as
        # the user's file has it for the old one; the Vulkan queue setting is the old build's measurement, not yet the new one's).
        # The third pair is that release with the patches of overgear's own architectures (scripts/build-llama-fm.sh), so it starts as the
        # second; it defers to no engine, because no other reads a model of its architectures (`fm-...`) and it reads no other model.
        # `moe_cache`: the matrix plans an expert cache for the build by itself (b13448's: the lookup within the graph, experts held in the
        # compute buffers). The first pair's is the early one of b12977, which no series has judged: a start there has one only when it asks
        # for it (`moe_cache_mib`), which a build whose llama-server takes the flag allows.
        "llama": {"llama-vulkan": {"server_bin": os.path.join(REPO_ROOT, "build-llama", "vulkan", "bin", "llama-server"),
                                   "extra_args": ["--device", "Vulkan0"], "port_base": 18110, "kv_type": "f16",
                                   "env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}, "patched": True, "moe_cache": False},
                  "llama-hip": {"server_bin": os.path.join(REPO_ROOT, "build-llama", "hip", "bin", "llama-server"),
                                "extra_args": [], "port_base": 18120, "kv_type": "f16", "env": {}, "patched": True, "moe_cache": False},
                  "llama-next-vulkan": {"server_bin": os.path.join(REPO_ROOT, "build-llama-next", "vulkan", "bin", "llama-server"),
                                        "extra_args": ["--device", "Vulkan0"], "port_base": 18170, "kv_type": "q4_0",
                                        "env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}, "patched": False,
                                        "moe_cache": True, "defer_to": ["llama-vulkan", "llama-hip"]},
                  "llama-next-hip": {"server_bin": os.path.join(REPO_ROOT, "build-llama-next", "hip", "bin", "llama-server"),
                                     "extra_args": [], "port_base": 18180, "kv_type": "q4_0", "env": {}, "patched": False,
                                     "moe_cache": True, "defer_to": ["llama-vulkan", "llama-hip"]},
                  "llama-fm-vulkan": {"server_bin": os.path.join(REPO_ROOT, "build-llama-fm", "vulkan", "bin", "llama-server"),
                                      "extra_args": ["--device", "Vulkan0"], "port_base": 18200, "kv_type": "q4_0",
                                      "env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}, "patched": False, "moe_cache": True},
                  "llama-fm-hip": {"server_bin": os.path.join(REPO_ROOT, "build-llama-fm", "hip", "bin", "llama-server"),
                                   "extra_args": [], "port_base": 18210, "kv_type": "q4_0", "env": {}, "patched": False, "moe_cache": True}},
        # ComfyUI, the engine of image and video models (scripts/build-comfyui.sh): its Python environment and checkout
        # outside the repository; `env` is added to its environment (null removes a variable).
        # `tunableop`: family (media.py) -> whether its starts run PyTorch TunableOp with a frozen table (engines/comfyui.py,
        # scripts/tune-comfyui.py); a family not named runs without it. Qwen-Image-2.1: 1024x1024 31.65 -> 26.85 s a
        # picture (-15 %, pictures within the spread of two plain runs; docs/amd-rdna3.md). LTX-2.5 off until the user
        # says yes to its frames: in squad 1's microbenchmark (2026-12-22) the DiT's GEMMs of a 1280x704x121 clip took
        # 33.3 s with the default kernels and 27.3 s tuned, and 11 of the 20 shapes gave other bits (about one bf16 ulp);
        # the clip itself was not measured
        "comfyui": {"python": os.path.join(data_dir, "venv-comfyui", "bin", "python"),
                    "root": os.path.join(_xdg("XDG_CACHE_HOME", ".cache"), "firemine", "comfyui"),
                    "extra_args": [], "env": {}, "port_base": 18130,
                    "tunableop": {"qwen_image21": True, "ltx25": False}},
        # stable-diffusion.cpp's sd-server, the engine of the image and video GGUFs made for it (scripts/build-sdcpp.sh)
        "sdcpp": {"server_bin": os.path.join(REPO_ROOT, "build-sdcpp", "hip", "bin", "sd-server"),
                  "extra_args": [], "env": {}, "port_base": 18140},
        "cost": {},
        # "Open opencode" of the Control Center: the executable (None: found on PATH) and the terminal's argv up to
        # the command it runs ([]: the first installed one of opencode.TERMINALS)
        # "Open opencode for another device": the first port tried for opencode's server, and the cloudflared
        # executable for a public address (None: found on PATH)
        "opencode": {"bin": None, "terminal": [], "remote_port": 4096, "cloudflared": None, "ssh": None},
        # "Open Claude Code" of the Control Center: the executable (None: found on PATH); the terminal is opencode.terminal;
        # web: the Control Center opens a page with Claude Code in a terminal (claudeterm), on first port web_port, for
        # web_access local, lan or public (the Control Center's card changes it, and sets the page's password); model:
        # the registered model id (the brain) Claude Code starts on when none is named, if it is runnable (None: the
        # ready model, else the first runnable one); `brain` reads it from the file at each use
        "claude_code": {"bin": None, "web": True, "web_port": 3001, "web_access": "local", "skip_permissions": False,
                        "model": None},
    }


# FIREMINE_* variable -> (config path, parser)
_ENV = {
    "FIREMINE_HOST": (("host",), str),
    "FIREMINE_PORT": (("port",), int),
    "FIREMINE_API_KEY": (("api_key",), str),
    "FIREMINE_API_KEY_FILE": (("api_key_file",), str),
    "FIREMINE_ALLOWED_HOSTS": (("allowed_hosts",), lambda v: [h.strip() for h in v.split(",") if h.strip()]),
    "FIREMINE_DATA_DIR": (("data_dir",), str),
    "FIREMINE_STATE_DIR": (("state_dir",), str),
    "FIREMINE_GPU": (("gpu",), int),
    "FIREMINE_ROCM_PATH": (("rocm_path",), str),
    "FIREMINE_STRATA_EXE": (("strata", "exe"), str),
    "FIREMINE_STRATA_PYTHON": (("strata", "python"), str),
    "FIREMINE_STRATA_ROOT": (("strata", "root"), str),
    "FIREMINE_STRATA_INKLING_EXE": (("strata_inkling", "exe"), str),
    "FIREMINE_STRATA_INKLING_PYTHON": (("strata_inkling", "python"), str),
    "FIREMINE_STRATA_INKLING_ROOT": (("strata_inkling", "root"), str),
    "FIREMINE_STRATA_Q4_EXE": (("strata_q4", "exe"), str),
    "FIREMINE_STRATA_Q4_PYTHON": (("strata_q4", "python"), str),
    "FIREMINE_STRATA_Q4_ROOT": (("strata_q4", "root"), str),
    "FIREMINE_STRATA_NEMOCHONK_EXE": (("strata_nemochonk", "exe"), str),
    "FIREMINE_STRATA_NEMOCHONK_PYTHON": (("strata_nemochonk", "python"), str),
    "FIREMINE_STRATA_NEMOCHONK_ROOT": (("strata_nemochonk", "root"), str),
    "FIREMINE_LLAMA_VULKAN_SERVER": (("llama", "llama-vulkan", "server_bin"), str),
    "FIREMINE_LLAMA_HIP_SERVER": (("llama", "llama-hip", "server_bin"), str),
    "FIREMINE_LLAMA_NEXT_VULKAN_SERVER": (("llama", "llama-next-vulkan", "server_bin"), str),
    "FIREMINE_LLAMA_NEXT_HIP_SERVER": (("llama", "llama-next-hip", "server_bin"), str),
    "FIREMINE_LLAMA_FM_VULKAN_SERVER": (("llama", "llama-fm-vulkan", "server_bin"), str),
    "FIREMINE_LLAMA_FM_HIP_SERVER": (("llama", "llama-fm-hip", "server_bin"), str),
    "FIREMINE_COMFYUI_PYTHON": (("comfyui", "python"), str),
    "FIREMINE_COMFYUI_ROOT": (("comfyui", "root"), str),
    "FIREMINE_SDCPP_SERVER": (("sdcpp", "server_bin"), str),
}


def default_config_file(env=None) -> str:
    env = os.environ if env is None else env
    base = env.get("XDG_CONFIG_HOME") or os.path.join(_home(), ".config")
    return env.get("FIREMINE_CONFIG") or os.path.join(base, "firemine", "config.json")


def _merge(base: dict, overlay: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _set(target: dict, path: tuple, value) -> None:
    for key in path[:-1]:
        target = target.setdefault(key, {})
    target[path[-1]] = value


def _from_env(env) -> dict:
    out = {}
    for variable, (path, parse) in _ENV.items():
        if env.get(variable):
            try:
                _set(out, path, parse(env[variable]))
            except ValueError as error:
                raise ConfigError("%s: %s" % (variable, error)) from error
    return out


def _read(path: str) -> bytes | None:
    """The bytes of the file, None when there is no file."""
    try:
        with open(path, "rb") as stream:
            return stream.read()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ConfigError("%s: %s" % (path, error)) from error


def _object(path: str, data: bytes) -> dict:
    """The JSON object in `data`, the bytes of the file `path`."""
    try:
        found = json.loads(data.decode("utf-8"))
    except ValueError as error:
        raise ConfigError("%s: %s" % (path, error)) from error
    if not isinstance(found, dict):
        raise ConfigError("%s is not a JSON object" % path)
    return found


def _from_file(path: str) -> dict:
    data = _read(path)
    return {} if data is None else _object(path, data)


def _read_key_file(path: str) -> str:
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as stream:
            key = stream.read().strip()
    except OSError as error:
        raise ConfigError("api_key_file %s: %s" % (path, error.strerror)) from error
    if not key:
        raise ConfigError("api_key_file %s is empty" % path)
    return key


def load(cli: dict | None = None, env=None, file_path: str | None = None) -> dict:
    """The effective configuration. `cli` holds only the options given on the command line. Its `config_file` is no key of the
    file: it is the absolute path of the file that was read, also when there is no such file."""
    env = os.environ if env is None else env
    path = os.path.abspath(file_path or default_config_file(env))
    config = _merge(defaults(), _from_file(path))
    config = _merge(config, _from_env(env))
    config = _merge(config, {k: v for k, v in (cli or {}).items() if v is not None})
    if not config.get("api_key") and config.get("api_key_file"):
        config["api_key"] = _read_key_file(config["api_key_file"])
    if config.get("api_key") == "":
        config["api_key"] = None
    for key in ("data_dir", "state_dir", "repo_root", "models_dir"):
        config[key] = os.path.abspath(os.path.expanduser(config[key]))
    config["config_file"] = path
    return config


def _changed(data: dict, changes: dict) -> dict:
    """`data` with `changes` merged into it, as `write` does; neither argument is changed."""
    out = dict(data)
    for key, value in changes.items():
        if value is None:
            out.pop(key, None)
        elif not isinstance(value, dict):
            out[key] = value
        elif isinstance(out.get(key), dict):
            out[key] = _changed(out[key], value)
        elif made := _changed({}, value):  # a section that is not there is not made for removals alone
            out[key] = made
    return out


def write(path: str, changes: dict) -> dict:
    """Merge `changes` into the object that the configuration file holds, and return the new object: a dict goes into a dict,
    None removes its key, any other value takes the place of the one that is there. What `changes` does not name stays as it is,
    and changes that change nothing write nothing. ConfigError for a file that is not a JSON object. That and an OSError leave the
    file as it was.

    The user's launcher starts from this file, so there is a whole one at every moment: a finished copy takes its place, with
    its mode (0600 for a new file: it may hold the `api_key`); of a symlink, the file that it names is replaced. The text it had is
    kept in `<path>.before`, and what it has now also in `<path>.good` (`jsonstore.keep_good`). Two programs wait for each other on
    `<path>.lock`. A text editor does not wait, so the file is looked at again just before it is replaced, and an edit that was saved
    meanwhile is merged with."""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            before = _read(path)
            old = {} if before is None else _object(path, before)
            new = _changed(old, changes)
            if json.dumps(new) == json.dumps(old):  # as text: to Python 1 is true
                return new
            # half of a surrogate pair, which UTF-8 cannot hold, stays the escape that JSON has for it
            data = (json.dumps(new, indent=2, ensure_ascii=False) + "\n").encode("utf-8", "backslashreplace")
            mode = 0o600 if before is None else stat.S_IMODE(os.stat(path).st_mode)
            target = os.path.realpath(path)
            with beside(target, data, mode) as fresh, beside(path, before or b"", mode) as kept:
                if before is not None:
                    os.replace(kept, path + ".before")
                if _read(path) != before:  # nothing is between this look and the replacement: an edit saved there would be lost
                    continue  # begin again from what it says now
                os.replace(fresh, target)
                keep_good(path)
                return new


def brain(config: dict) -> str | None:
    """The brain: the model id that `claude_code.model` names in the configuration file now, None when it names none. The rest of
    the file is read once, when the launcher starts; this key is not, so that a new brain needs no restart. The value that
    `config` was loaded with stands while there is no file, or none that can be read."""
    path = config.get("config_file")
    with contextlib.suppress(ConfigError):  # an editor is in the middle of writing it, say
        data = _read(path) if path else None
        if data is not None:
            config = _object(path, data)
    section = config.get("claude_code")
    named = section.get("model") if isinstance(section, dict) else None
    return named if isinstance(named, str) and named else None


def check_bind(config: dict) -> None:
    """A launcher reachable from the network must require an API key."""
    if config["host"] not in LOOPBACK_HOSTS and not config.get("api_key"):
        raise ConfigError("--host %s is not loopback: set an API key (FIREMINE_API_KEY, api_key_file) or "
                          "bind to 127.0.0.1" % config["host"])


# ------------------------------------------------------------ the patch of one start

# A `config_patch` changes the section of one engine for one start: the adopted start of a model (`Registry.set_start`) or an arm of
# overgear's. These are the keys of a section that the engine's adapter reads (`engines.from_config`) and that a patch may change; every
# other key is refused (`_patch_refusal`).
PATCHABLE = {
    "llama": ("kv_type", "extra_args", "env"),
    "strata": ("kv_type", "pcie_frac", "drafter", "vision", "vision_max_tokens", "extra_args", "env"),
    "strata_q4": ("kv_type", "kv_resident_cells", "spec", "dflash2_spec", "extra_args", "env"),
    "strata_inkling": ("drafter", "parallel", "conversation_cache_mib", "extra_args", "env"),
    "strata_nemochonk": ("kv_type", "cpu_threads", "sampling", "extra_args", "env"),
}
_PATH_KEYS = ("server_bin", "exe", "python", "root", "profile_dir", "tuning_dir", "mtp_dir", "dflash2_dir", "vision_exe", "models_dir",
              "data_dir", "state_dir", "rocm_path", "repo_root")


def section_of(engine: str) -> tuple:
    """The keys that lead to the section of `engine`: `llama.<engine>` for llama.cpp, else the engine's name with underscores (`strata_q4`)."""
    return ("llama", engine) if engine.startswith("llama-") else (engine.replace("-", "_"),)


def _patch_refusal(path: tuple) -> ConfigError:
    """The refusal of the key at `path` of a `config_patch`, with why."""
    if path[-1] == "gpu":
        why = "it changes the device: the launcher pins the GPU"
    elif path[-1] in _PATH_KEYS:
        why = "it changes a path: the engine, its files and the models are the launcher's"
    elif path[-1] == "port_base":
        why = "it has no effect on what the engine does: its port is the first free one"
    elif path == ("strata_nemochonk", "spec"):  # `strata_nemochonk.configured_drafts`
        why = ("the depth of the drafts is the start option `spec`, in `options`: a `--mtp-depth` among the configured extra_args wins over this key, so the engine would draft at that depth "
               "and not at this one")
    elif (len(path) == 1 and path[0] in (*PATCHABLE, "comfyui", "sdcpp")) or (len(path) == 2 and path[0] == "llama"):
        why = "it is the configuration of another engine: a patch changes its own engine's section only"
    else:
        why = ("it is not a key of the engine's own section that its adapter reads and a patch may change: it could change the device, a path, "
               "another engine or the matrix's plan, or have no effect")
    return ConfigError("config_patch key '%s' is refused: %s" % (".".join(path), why))


def engine_patch(engine: str, patch: dict | None) -> dict:
    """What `patch` has for the section of `engine`, {} for nothing, after the check that a start of the engine may lay it: it holds nothing
    but that section, and in it only keys of `PATCHABLE`; `extra_args` is a list of strings and `env` an object of strings and nulls.
    ConfigError for any other patch."""
    if patch is None:
        return {}
    if not isinstance(patch, dict):
        raise ConfigError("config_patch must be an object or null, got %s" % type(patch).__name__)
    path, node = section_of(engine), patch
    for depth, key in enumerate(path):
        for other in node:
            if other != key:
                raise _patch_refusal(path[:depth] + (other,))
        if key not in node:
            return {}
        node = node[key]
        if not isinstance(node, dict):
            raise ConfigError("config_patch: %s must be an object" % ".".join(path[:depth + 1]))
    for key in node:
        if key not in PATCHABLE.get(path[0], ()):  # an engine of a name the launcher does not know has no key to patch
            raise _patch_refusal(path + (key,))
    prefix = ".".join(path) + "."
    if "extra_args" in node and not (isinstance(node["extra_args"], list) and all(isinstance(word, str) for word in node["extra_args"])):
        raise ConfigError("config_patch: %sextra_args must be a list of strings" % prefix)
    if "env" in node:
        if not isinstance(node["env"], dict):
            raise ConfigError("config_patch: %senv must be an object" % prefix)
        for key, value in node["env"].items():
            if not isinstance(key, str) or not (value is None or isinstance(value, str)):
                raise ConfigError("config_patch: %senv: %r must map to a string or null" % (prefix, key))
    return node


def patch_config(config: dict, patch: dict, _path: str = "") -> dict:
    """A new configuration: `config` with `patch` laid over it. A dict goes into a dict, key by key; a list extends the configured
    list (a missing one counts as empty); None removes the key; any other value replaces. Neither argument is changed and the
    result shares no list or dict with the patch. ConfigError when the patch gives a dict or a list where the configuration holds a
    value of another kind."""
    merged = dict(config)
    for key, value in patch.items():
        where = _path + key
        current = merged.get(key)
        if value is None:
            merged.pop(key, None)
        elif isinstance(value, dict):
            if current is not None and not isinstance(current, dict):
                raise ConfigError("config_patch: %s is a %s, the patch gives a dict" % (where, type(current).__name__))
            merged[key] = patch_config(current or {}, value, where + ".")
        elif isinstance(value, list):
            if current is not None and not isinstance(current, list):
                raise ConfigError("config_patch: %s is a %s, the patch gives a list" % (where, type(current).__name__))
            merged[key] = list(current or []) + copy.deepcopy(value)
        else:
            merged[key] = value
    return merged


def patch_leaves(patch: dict, _path: tuple = ()) -> list:
    """The leaves of a `config_patch`, `[(path, value)]`: every value that is not a non-empty dict, with the keys that lead to it."""
    found = []
    for key, value in patch.items():
        if isinstance(value, dict) and value:
            found += patch_leaves(value, _path + (key,))
        else:
            found.append((_path + (key,), value))
    return found


def unheld_leaves(config: dict, patch: dict) -> list:
    """The leaves of `patch` (`patch_leaves`) that `config` does not hold, `[]` when it holds all of them: a patch that the configuration
    already has changes nothing, but a list *extends* the configured one, so laid over it again the patch would say the words twice. The
    patch is held when the configuration is what the patch makes of some configuration. Each leaf is looked up as the patch lays it: a
    value is held when the configuration has it, a list when the configured list ends with it, `None` (the key removed) when the key is
    not there; the configuration as it was before the patch is that configuration with the tail lists taken off, and the check that decides
    is the patch laid over it, `patch_config`, giving the configuration as it is now (compared as configurations, not as text). A leaf
    that leads through something that is not an object is not held."""
    before, missing = copy.deepcopy(config), []
    for path, value in patch_leaves(patch):
        node = before
        for key in path[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
        key = path[-1]
        if not isinstance(node, dict):
            held = False
        elif value is None:
            held = key not in node
        elif isinstance(value, list):
            held = isinstance(node.get(key), list) and node[key][len(node[key]) - len(value):] == value
            if held and value:
                node[key] = node[key][:len(node[key]) - len(value)]
        else:
            held = key in node and node[key] == value
        if not held:
            missing.append((path, value))
    try:
        if not missing and patch_config(before, patch) != config:
            return patch_leaves(patch)  # the leaves are there one by one and the patch does not make the configuration of them: nothing of it counts as held
    except ConfigError:
        return patch_leaves(patch)
    return missing


def unheld_patch(config: dict, patch: dict | None) -> dict | None:
    """`patch` with only the leaves that `config` does not hold (`unheld_leaves`), None when there are none, or no patch. It is this that a
    start lays: of a patch that the configuration holds in part, the whole would say a held list twice."""
    out = {}
    for path, value in unheld_leaves(config, patch or {}):
        _set(out, path, copy.deepcopy(value))
    return out or None
