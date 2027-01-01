"""ComfyUI adapter: the engine of image and video models (firemine/media.py, docs/multi-engine.md "Image and video").

    <venv python> <comfyui>/main.py --listen 127.0.0.1 --port P --extra-model-paths-config <run>/comfyui-<id>.yaml ...

ComfyUI is installed by scripts/build-comfyui.sh at a pinned commit outside the repository, with the ComfyUI-GGUF
nodes and its own Python environment. One start serves one registered model: the generated paths file shows ComfyUI
exactly the folders that hold that model's files (denoiser, text encoder, VAEs, LTX-2.5's latent upscaler and subject
LoRA), and the workflows name the files.
ComfyUI loads the weights when the first workflow runs, not at start. It keeps a LoRA-patched model in memory after a
job; mediajobs restarts the engine when a job's LoRA set differs from the last one's (media.job_loras).

Readiness: ComfyUI opens its port only after it has imported its nodes; ready means GET /system_stats answers 200
with a "system" object. Only the custom nodes ComfyUI-GGUF needs are loaded (--disable-all-custom-nodes with a
whitelist), and --offline keeps ComfyUI from reaching any network service.
"""
from __future__ import annotations

import contextlib
import glob
import os
import re

from .. import media
from .base import LOOPBACK, EngineAdapter, LaunchSpec, executable, get_json

CUSTOM_NODES = ("ComfyUI-GGUF",)
# <checkout>/firemine-patches.txt: the names of the patches (scripts/comfyui-patches) that the last complete run of
# scripts/build-comfyui.sh applied, one to a line. The matrix's memory gate reads it (matrix.COMFYUI_STAGED_PATCHES)
PATCH_RECORD = "firemine-patches.txt"
# <state>/comfyui/tunableop/tuning: "<family> <pid> <start time>", written by scripts/tune-comfyui.py (tuning_flag_text).
# While that process lives, the family's starts tune, the others' do not; a flag whose process is gone (the script was
# killed, the machine went off) is removed at the next start, with a note in the engine log
TUNING_FLAG = "tuning"
# A tuning start's cap per candidate kernel: PyTorch's defaults (100 iterations or 30 ms) made one picture size tune for
# more than 15 minutes on the hundreds of GEMM shapes of a picture; this cap makes a size fit one sitting
TUNING_CAP = {"PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS": "5", "PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS": "10"}
FOLDERS = {"denoiser": ("diffusion_models", "unet"), "text_encoder": ("text_encoders", "clip"), "vae": ("vae",),
           "audio_vae": ("vae",), "upscaler": ("latent_upscale_models",), "vision": ("text_encoders", "clip"),
           "subject_lora": ("loras",)}


def torch_version(python: str):
    """The PyTorch of the Python environment whose interpreter is `python` (<venv>/bin/python), read from its
    torch/version.py without starting it: {"version": "2.14.1+rocm7.2", "hip": "7.2.53211"}, or None."""
    venv = os.path.dirname(os.path.dirname(python))
    found = glob.glob(os.path.join(venv, "lib", "python3*", "site-packages", "torch", "version.py"))
    if len(found) != 1:
        return None
    try:
        with open(found[0], encoding="utf-8") as stream:
            text = stream.read()
    except (OSError, ValueError):
        return None
    version = re.search(r"^__version__\s*=\s*'([^']+)'", text, re.M)
    hip = re.search(r"^hip\b[^=\n]*=\s*'([^']+)'", text, re.M)
    return {"version": version.group(1), "hip": hip.group(1) if hip else None} if version else None


def process_start(pid: int):
    """The start time of process `pid` (field 22 of /proc/<pid>/stat, clock ticks since boot), or None when there is no
    such process: with the pid it tells a live process from a later one that got the same pid."""
    try:
        with open("/proc/%d/stat" % pid, encoding="utf-8") as stream:
            text = stream.read()
        return int(text[text.rindex(")") + 2:].split()[19])  # the fields after the command's name start at field 3
    except (OSError, ValueError, IndexError):
        return None


def tuning_flag_text(family: str, pid: int) -> str:
    """The tuning flag's content for a tuning of `family` by process `pid` (scripts/tune-comfyui.py writes its own)."""
    return "%s %d %d\n" % (family, pid, process_start(pid))


def table_validators(path: str) -> tuple:
    """A TunableOp table's `Validator,NAME,VALUE` lines as {NAME: VALUE} and its count of tuned rows; ({}, 0) when it
    cannot be read."""
    validators, rows = {}, 0
    try:
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("Validator,"):
                    _, name, value = (line.rstrip("\n").split(",", 2) + [""])[:3]
                    validators[name] = value
                elif line.strip():
                    rows += 1
    except (OSError, ValueError):
        return {}, 0
    return validators, rows


class ComfyuiAdapter(EngineAdapter):
    name = "comfyui"
    OPTIONS: dict = {}  # nothing to tune per start: the settings travel with each workflow

    def __init__(self, python: str, root: str, state_dir: str, gpu: int = 0, extra_args=(), port_base: int = 18130,
                 env=None, tunableop=None, gfx_of=None):
        self.python = python
        self.root = root
        self.state_dir = state_dir
        self.gpu = gpu
        self.extra_args = list(extra_args)
        self.port_base = port_base
        self.env = dict(env or {})
        for key, value in self.env.items():
            if not isinstance(key, str) or not (value is None or isinstance(value, str)):
                raise ValueError("comfyui env: %r must map to a string or null" % key)
        # family -> whether its starts run PyTorch TunableOp with a frozen table (config comfyui.tunableop); a family
        # not named runs without it
        self.tunableop = dict(tunableop or {})
        for family, on in self.tunableop.items():
            if (media.FAMILIES.get(family) or {}).get("engine") != self.name or not isinstance(on, bool):
                raise ValueError("comfyui tunableop: %r must be a ComfyUI family of firemine/media.py mapped to true or false"
                                 % family)
        self.gfx_of = gfx_of  # GPU index -> "gfx1100", or None when unknown

    def is_built(self) -> bool:
        return executable(self.python) and os.path.isfile(os.path.join(self.root, "main.py")) and \
            all(os.path.isdir(os.path.join(self.root, "custom_nodes", node)) for node in CUSTOM_NODES)

    def needs(self) -> dict:
        folders = [self.root] + [os.path.join(self.root, "custom_nodes", node) for node in CUSTOM_NODES]
        return {"program": None, "python": self.python, "requirements": [os.path.join(folder, "requirements.txt") for folder in folders]}

    def patches(self) -> frozenset:
        """The names of the patches the build applied, from its build script's record in the checkout; none when there is no
        record (a build made before the script wrote it, or a run of the script that did not finish). Read at every call, so
        a rebuild is seen without a restart of the launcher."""
        try:
            with open(os.path.join(self.root, PATCH_RECORD), encoding="utf-8") as handle:
                return frozenset(line.strip() for line in handle if line.strip())
        except (OSError, ValueError):
            return frozenset()

    def work_dir(self, *parts: str) -> str:
        """ComfyUI's own folders, under the launcher's state directory: output, temp, input and user."""
        return os.path.join(self.state_dir, "comfyui", *parts)

    def paths_file(self, model: dict) -> str:
        """ComfyUI's extra_model_paths YAML: every folder kind the loaders read names the one folder that holds that
        role's file. Paths are written as YAML double-quoted strings."""
        kinds = {}
        for role, path in media.model_files(model).items():
            for kind in FOLDERS[role]:
                kinds[kind] = os.path.dirname(path).replace("\\", "\\\\").replace('"', '\\"')
        return "\n".join(["firemine:"] + ['  %s: "%s"' % item for item in kinds.items()]) + "\n"

    def tuning(self) -> tuple:
        """The tuning flag as (family, pid, stale): the family scripts/tune-comfyui.py is tuning and its process id, with
        stale True when that process is gone or the flag cannot be read (its family is then not tuned); (None, None,
        False) without a flag."""
        try:
            with open(self.work_dir("tunableop", TUNING_FLAG), encoding="utf-8") as stream:
                words = stream.read().split()
        except (OSError, ValueError):
            return None, None, False
        try:
            family, pid, started = words[0], int(words[1]), int(words[2])
        except (IndexError, ValueError):
            return (words[0] if words else None), None, True
        return family, pid, len(words) != 3 or process_start(pid) != started

    def tuning_family(self):
        """The family a live scripts/tune-comfyui.py is tuning, or None."""
        family, _, stale = self.tuning()
        return None if stale else family

    def table(self, family: str):
        """The path of `family`'s TunableOp table for this GPU's architecture and ComfyUI's PyTorch, as PyTorch takes it
        (%d: the device ordinal, always 0 here, since HIP_VISIBLE_DEVICES leaves the engine one device), or None when
        either is unknown. Named like Strata's hipBLASLt table, by what validates it: the table's validator lines
        (PT_VERSION, HIP_VERSION, HIPBLASLT_VERSION, ROCBLAS_VERSION, GCN_ARCH_NAME) must all match or PyTorch rejects the
        whole file, and the ROCm wheel bundles its HIP, hipBLASLt and rocBLAS (torch/lib), so its version fixes every one
        but the architecture. An upgrade of PyTorch, or another card, starts a table of its own instead of tuning into
        one PyTorch rejects."""
        gfx = self.gfx_of(self.gpu) if self.gfx_of else None
        torch = torch_version(self.python)
        if not gfx or not torch:
            return None
        return self.work_dir("tunableop", "%s-%s-torch-%s-%%d.csv" % (family, gfx, torch["version"]))

    def table_problem(self, family: str, table: str, tuning: bool = False):
        """Why `family`'s table (`table`, the path `table()` gives) would not serve a frozen start, or None: it was tuned for another
        PyTorch or GPU than its name says (PyTorch would reject it, and a tuning start would add rows under its old
        validator lines), or, unless `tuning`, it is missing or empty."""
        path = table % 0
        validators, rows = table_validators(path)
        wrong = self.wrong_validators(validators) if validators or rows else []
        if wrong:
            return ("the table %s was tuned for another PyTorch or GPU (%s): PyTorch rejects all of it; move it aside and run "
                    "scripts/tune-comfyui.py" % (path, "; ".join(wrong)))
        if tuning or rows:
            return None
        try:
            names = os.listdir(os.path.dirname(path))
        except OSError:
            names = []
        others = sorted(name for name in names
                        if name.startswith(family + "-") and name.endswith(".csv") and name != os.path.basename(path))
        # a table named the way the launcher named them before 2026-12-22 (<family>-<ordinal>.csv) may serve as it is
        old = [name for name in others if re.fullmatch(re.escape(family) + r"-\d+\.csv", name)]
        notes = []
        for name in old:
            if self.wrong_validators(table_validators(os.path.join(os.path.dirname(path), name))[0]):
                notes.append("%s has the launcher's old name and is for another PyTorch or GPU" % name)
            else:
                notes.append("%s has the launcher's old name and its validator lines match this PyTorch and GPU: rename it to %s"
                             % (name, os.path.basename(path)))
        rest = [name for name in others if name not in old]
        if rest:
            notes.append("the family's tables %s are named for another PyTorch or GPU" % ", ".join(rest))
        return ("no table %s for this PyTorch and GPU%s: every GEMM runs PyTorch's default kernel until there is one "
                "(scripts/tune-comfyui.py tunes it)" % (path, " (%s)" % "; ".join(notes) if notes else ""))

    def wrong_validators(self, validators: dict) -> list:
        """The validator lines of a table (table_validators) that do not match ComfyUI's PyTorch and this GPU, as text;
        only PT_VERSION, HIP_VERSION and GCN_ARCH_NAME are compared (the hipBLASLt and rocBLAS lines go with the wheel,
        `table`), and only those the launcher can read."""
        torch, gfx = torch_version(self.python), self.gfx_of(self.gpu) if self.gfx_of else None
        release = re.match(r"\d+\.\d+\.\d+", torch["version"]) if torch else None
        hip = re.match(r"(\d+)\.(\d+)", (torch or {}).get("hip") or "")
        want = {"PT_VERSION": release.group(0) if release else (torch or {}).get("version"),
                "HIP_VERSION": str(int(hip.group(1)) * 100 + int(hip.group(2))) if hip else None,
                "GCN_ARCH_NAME": gfx}
        return ["%s %s, not %s" % (name, validators.get(name, "missing"), value) for name, value in want.items()
                if value is not None and (validators.get(name) or "").split(":")[0] != value]

    def tunableop_problem(self, family: str):
        """For the matrix, a warning ({"code", "message"}) or None: `family` is being tuned (its starts tune, whatever its
        switch), or its switch is on and its starts run without TunableOp (no table that serves, or a GPU or PyTorch
        that cannot be read)."""
        tuned, pid, stale = self.tuning()
        if tuned == family and not stale:
            return {"code": "tunableop_tuning", "message": (
                "scripts/tune-comfyui.py (process %d) is tuning %s: its starts tune PyTorch TunableOp whatever the config's "
                "switch, its jobs wait at every GEMM shape the table lacks, and their output is not that of a frozen table; "
                "the flag %s goes when the script ends" % (pid, family, self.work_dir("tunableop", TUNING_FLAG)))}
        if not self.tunableop.get(family):
            return None
        table = self.table(family)
        problem = self.table_problem(family, table) if table else self.unknown_table()
        return {"code": "tunableop_table", "message": "PyTorch TunableOp is on for %s (config comfyui.tunableop) and off for "
                "its starts: %s" % (family, problem)} if problem else None

    def unknown_table(self) -> str:
        return "the GPU's architecture or the PyTorch of %s is unknown, so no table can be named" % self.python

    def build_launch(self, model: dict, options: dict, port: int) -> LaunchSpec:
        paths = os.path.join(self.state_dir, "run", "comfyui-%s.yaml" % model["id"])
        argv = [self.python, os.path.join(self.root, "main.py"), "--listen", LOOPBACK, "--port", str(port),
                "--extra-model-paths-config", paths,
                "--output-directory", self.work_dir("output"), "--temp-directory", self.work_dir("temp"),
                "--input-directory", self.work_dir("input"), "--user-directory", self.work_dir("user"),
                "--disable-auto-launch", "--offline", "--preview-method", "none",
                "--disable-all-custom-nodes", "--whitelist-custom-nodes", *CUSTOM_NODES]
        family_name = model["descriptor"]["media"]["family"]
        family = media.FAMILIES[family_name]
        # One GPU: the launcher's, by its ROCm index (the order HIP numbers devices in), so ComfyUI never sees the
        # integrated GPU. A family whose switch is on (config comfyui.tunableop) gets PyTorch TunableOp frozen, when it
        # has a table that serves (`table`, `table_problem`): the GEMM shapes in the table use their tuned kernels, any
        # other shape (a reference image's, a new size's) PyTorch's default one, with no tuning stall. Without such a
        # table it runs without TunableOp, and the log says why. A start of the family named in the flag file
        # `tunableop/tuning` tunes, whatever its switch, while the process that wrote the flag lives, and PyTorch appends
        # each shape to the table as it tunes it (scripts/tune-comfyui.py). The config's env can override any of them.
        env_set, notes = {"HIP_VISIBLE_DEVICES": str(self.gpu)}, []
        tuned, pid, stale = self.tuning()
        if stale:  # the tuner died without removing its flag: nothing tunes, and the flag goes
            with contextlib.suppress(OSError):
                os.remove(self.work_dir("tunableop", TUNING_FLAG))
            notes.append("PyTorch TunableOp: %s: removed, no start tunes" % (
                "the tuning flag of %s was left by process %d, which is gone (scripts/tune-comfyui.py did not end cleanly)"
                % (tuned, pid) if pid else "the tuning flag %s could not be read" % self.work_dir("tunableop", TUNING_FLAG)))
        tuning = tuned == family_name and not stale
        if self.tunableop.get(family_name) or tuning:
            os.makedirs(self.work_dir("tunableop"), exist_ok=True)
            table = self.table(family_name)
            problem = self.table_problem(family_name, table, tuning) if table else self.unknown_table()
            if problem:
                notes.append("PyTorch TunableOp off for %s: %s" % (family_name, problem))
            else:
                env_set.update({"PYTORCH_TUNABLEOP_ENABLED": "1", "PYTORCH_TUNABLEOP_TUNING": "1" if tuning else "0",
                                "PYTORCH_TUNABLEOP_FILENAME": table})
                if tuning:
                    env_set.update(TUNING_CAP)
        env_set.update(self.env)
        env = {key: value for key, value in {**os.environ, **env_set}.items() if value is not None}
        for folder in ("output", "temp", "input", "user"):
            os.makedirs(self.work_dir(folder), exist_ok=True)
        # the family's own flags (media.py `comfyui_args`), then the config's, which win on a repeated flag
        argv += family.get("comfyui_args", [])
        return LaunchSpec(argv + self.extra_args, env, self.root, files={paths: self.paths_file(model)},
                          env_set=env_set, notes=notes)

    def is_ready(self, port: int, timeout: float = 1.0) -> bool:
        status, body = get_json(port, "/system_stats", timeout)
        return status == 200 and isinstance(body, dict) and isinstance(body.get("system"), dict)

    def describe(self) -> dict:
        return {**super().describe(), "python": self.python, "root": self.root}
