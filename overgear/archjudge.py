"""The judge of an engine that overgear wrote: the numbers of the maker's own program against the engine's, on two tiny random models of the architecture.

Whoever wrote an engine, a search or a model, does not say that it is right. The maker's program does: it computes the tiny models in 64 bits, the engine computes them on the processors in 32, and every number of the answer and
of every layer must agree within 100 times the error that the maker's program makes itself in 32 bits. One model has the maker's numbers with small sizes (`asis`); in the other the usual numbers are moved (`moved`). A number that
is written in the code instead of read from the file is right on the first alone, so a verdict needs both. What is compared and how is in `overgear/judge/` (the first lines of its judge.py name the files): scripts for an
interpreter that has torch and transformers. This module runs them and imports none of them.

What runs is code that nobody read: the maker's Python, and an engine with a part that a model wrote. So every step has a box of its own (`box`), with no network, no card, nothing of the user's and one folder to write in. The
engine's step is shown neither the maker's numbers nor the judge: a body in C++ could print the right ones instead of computing them. And the judge is under a seal (`seal`): files that are not those that prepared the maker's side
give no verdict. The folder has more files than the judge (the programs that write a table, and what they know): a step is shown the ones under the seal alone.

- `environment`: the makers' programs, as `scripts/build-arch-env.sh` installed them.
- `engine`: a build of llama.cpp as the judge runs it, with the two things that are compiled for it once (`ENGINE.json`).
- `prepare`: the maker's side of an architecture, once (`MAKER.json`).
- `verdict`: a table, or a part in C++, against the maker's side (`VERDICT.json`).

The files and their keys are in overgear/docs/REFERENCE.md."""

from __future__ import annotations

import contextlib
import fcntl
import glob
import hashlib
import json
import os
import re
import select
import shutil
import stat
import subprocess
import time
from dataclasses import asdict, dataclass

from firemine import build_stamp
from firemine import config as firemine_config
from overgear import fsio, jobs, paths, selfcheck, trees

JUDGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge")
# The files of that folder that decide a verdict.
SEALED = ("judge.py", "compare.py", "tiny.py", "reference.py", "convert.py", "records.py", "cut.py", "judge_tool.cpp", "exact_cpu.sh")
MODELS = ("asis", "moved")
# The engine's passes over the text of 64 tokens, NAME:physical batch:tokens in the first call:tokens in each call after it:what is recorded (judge_tool.cpp). The whole text with every tensor recorded; the whole text with none,
# because a graph that is asked for its tensors is computed without the fusions of the real one; the text in calls of 7 tokens; 20 tokens and then one at a time, as an answer is written.
PASSES = ("whole:512:0:1:full", "quiet:512:0:1:none", "split:7:0:1:layers", "step:512:20:1:layers")
MAKER, VERDICT = "MAKER.json", "VERDICT.json"
STEPS = ("conversion", "engine", "comparison")

THREADS = 4
MEMORY_GIB = 6.0
# A step takes seconds. The first import of torch from a disk that has not read it yet took 105 s.
STEP_S = 300.0
TIME_IS_UP = 124
TEXT_LINES, TEXT_BYTES = 200, 1 << 18
# How long the processes of a box that was ended may take to be gone.
END_S = 10.0
# The home of what runs in a box: an empty folder that no other path of the machine leads through.
HOME = "/home/box"


class ArchJudgeError(ValueError):
    """There is no judge to ask: something that it needs is missing, or is not what it was. What an engine gets wrong is no error, it is a verdict."""


ERRORS = (ArchJudgeError,)


@dataclass(frozen=True)
class Environment:
    """The makers' programs: the interpreter that has them, the release of transformers, the folder of that release when it is not the one that the interpreter finds by itself (it is inside the interpreter's environment), and the
    causal class of each `model_type` that the release has."""
    python: str
    transformers: str
    path: str | None
    classes: dict


@dataclass(frozen=True)
class Engine:
    """A build of llama.cpp as the judge runs it: `library` is where its libraries are found (`<folder>:<folder>`, first the processors' one with GELU computed), `tool` the program that records its tensors, and `stamp` the digest
    of what all of it was made from. `checkout` and `build` are real folders, not the names that lead to them."""
    family: str
    checkout: str
    build: str
    library: str
    tool: str
    stamp: str


@dataclass(frozen=True)
class Boxed:
    """The end of a step: its exit code as `subprocess` gives it (124: its time was up), the last lines that it said, and how long it took."""
    code: int
    text: str
    seconds: float


def environment(release: str | None = None) -> Environment:
    """The makers' programs with a release of transformers: the newest that is installed, or the one that is named. `ArchJudgeError` when the environment, or that release, is not there."""
    home = os.path.join(firemine_config.defaults()["data_dir"], "venv-arch")
    python = os.path.join(home, "bin", "python")
    try:
        with open(os.path.join(home, "STAMP.json"), encoding="utf-8") as handle:
            releases = json.load(handle)["releases"]
    except (OSError, ValueError, KeyError):
        releases = None
    if not releases or not os.access(python, os.X_OK):  # a new Python of the system leaves a link that leads nowhere
        raise ArchJudgeError("the makers' programs are not installed (%s); run scripts/build-arch-env.sh" % home)
    if release is not None and release not in releases:
        raise ArchJudgeError("transformers %s is not among the makers' programs; run scripts/build-arch-env.sh --transformers %s" % (release, release))
    release = release or max(releases, key=lambda version: [int(number) for number in version.split(".")])
    path = releases[release]["path"]
    return Environment(python, release, os.path.join(home, path) if path else None, releases[release]["classes"])


# ---------------------------------------------------------------- the box

def _interpreter(python: str) -> list[str]:
    """The folders that an interpreter is made of: the environment that it belongs to and, by the names that its links go through, the tree that the environment was made from. One that shows more than an interpreter (the user's
    home, or a folder above it) is in no box."""
    folders, link = [], os.path.abspath(python)
    while True:
        folders.append(os.path.dirname(os.path.dirname(link)))
        if not os.path.islink(link):
            return [folder for folder in folders if not (os.path.expanduser("~") + "/").startswith(folder.rstrip("/") + "/")]
        link = os.path.normpath(os.path.join(os.path.dirname(link), os.readlink(link)))


def _walls(write: str, read, env: Environment | None) -> list[str]:
    """The words of `bwrap` for a box: what is there, and what the program finds in its environment."""
    places = {os.path.abspath(path): "--ro-bind" for path in (*read, *(_interpreter(env.python) if env else ()))}
    places[os.path.abspath(write)] = "--bind"
    variables = {"HOME": HOME, "PATH": "/usr/bin", "LANG": "C.UTF-8", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": str(THREADS)}
    if env:
        variables["PATH"] = os.path.dirname(env.python) + ":/usr/bin"
        if env.path:
            variables["PYTHONPATH"] = env.path
    return ["--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
            "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/home", "--dir", HOME,
            *(word for path in sorted(places) for word in (places[path], path, path)),  # a folder before what is in it
            "--remount-ro", "/", "--chdir", "/tmp", "--clearenv", *(word for name, value in variables.items() for word in ("--setenv", name, value))]


def _scope(memory_gib: float) -> list[str]:
    """The words in front of a box that limit its memory, with no swap, where this user's systemd runs (`jobs.own_scope` says why). None elsewhere."""
    tool = shutil.which("systemd-run")
    if tool is None or jobs.user_runtime_dir() is None:
        return []
    return [tool, "--user", "--scope", "--quiet", "--collect", "-p", "MemoryMax=%dM" % round(memory_gib * 1024), "-p", "MemorySwapMax=0", "--"]


def _until_empty(told: int) -> None:
    """Until nothing of a box runs any more. `bwrap` ends with the program that it started, whatever that one has left running; it has written the number of the box's first process into `told`, and the kernel ends all the others
    before that one is gone."""
    with os.fdopen(told) as stream:
        number = re.search(r'"child-pid": (\d+)', stream.read())
    if number:
        with contextlib.suppress(ProcessLookupError):  # it is gone
            first = os.pidfd_open(int(number[1]))
            try:
                select.select([first], [], [], END_S)
            finally:
                os.close(first)


def _keep_plain(folder: str) -> None:
    """Take away from `folder` all that is neither a file nor a folder. Who asked for a step has no walls: a link that the step left would lead him to any file of the user's, and he would wait at a pipe for ever."""
    os.chmod(folder, os.stat(folder).st_mode | stat.S_IRWXU)  # a folder that nobody may open could not be taken away with what is in it
    for place, folders, files in os.walk(folder):
        for name in (*folders, *files):
            path = os.path.join(place, name)
            mode = os.lstat(path).st_mode
            if stat.S_ISDIR(mode):
                os.chmod(path, mode | stat.S_IRWXU)
            elif not stat.S_ISREG(mode):
                os.unlink(path)


def box(words, write: str, read=(), env: Environment | None = None, memory_gib: float = MEMORY_GIB, timeout_s: float = 900.0) -> Boxed:
    """Run `words` where they can touch nothing but the folder `write`. The box shows `/usr`, the environment `env` and what `read` names, all read-only; its `/tmp` and its home are empty and its own; it has no card, a loopback of
    its own and no other network, no process but its own, and nothing of the caller's environment. It has 4 threads and `memory_gib` of memory. It ends with the caller, whose process group it stays in; after `timeout_s` it is ended
    with all that it started. What it leaves in `write` is files and folders. `ArchJudgeError` when this machine cannot make the walls."""
    try:
        argv = selfcheck._bwrap(*_walls(write, read, env))
    except selfcheck.SelfcheckError as error:
        raise ArchJudgeError(str(error)) from None
    scope, runtime = _scope(memory_gib), jobs.user_runtime_dir()
    started, said, late = time.monotonic(), b"", False
    told, tells = os.pipe()
    # The box's first process has the environment that `bwrap` was started with, and what runs in the box can read it: nothing of the caller's is in it.
    process = subprocess.Popen([*scope, argv[0], "--info-fd", str(tells), *argv[1:], *map(str, words)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, pass_fds=(tells,),
                               env={"PATH": os.environ.get("PATH", os.defpath), **({"XDG_RUNTIME_DIR": runtime} if runtime else {})})
    os.close(tells)
    try:
        while select.select([process.stdout], [], [], max(0.0, started + timeout_s - time.monotonic()))[0]:
            piece = os.read(process.stdout.fileno(), 1 << 16)
            if not piece:
                break
            said = (said + piece)[-TEXT_BYTES:]
        process.wait(timeout=max(0.0, started + timeout_s - time.monotonic()))
    except subprocess.TimeoutExpired:
        late = True
    finally:
        process.kill()
        process.wait()
        process.stdout.close()
        _until_empty(told)
    _keep_plain(write)
    lines = said.decode("utf-8", "replace").splitlines()[-TEXT_LINES:]
    text = "\n".join("".join(letter for letter in line if letter.isprintable() or letter == "\t") for line in lines)  # it may be shown in a terminal
    return Boxed(TIME_IS_UP if late else selfcheck.exit_code(process.returncode), text, time.monotonic() - started)


# ---------------------------------------------------------------- the judge

def _digest(files: dict[str, str]) -> str:
    """The sha256 over names and the contents of the files that they stand for, in the order of the names (a NUL byte after each)."""
    digest = hashlib.sha256()
    for name in sorted(files):
        with open(files[name], "rb") as handle:
            digest.update(name.encode() + b"\0" + handle.read() + b"\0")
    return digest.hexdigest()


def _judge() -> list[str]:
    """The files under the seal, which is all that a step is shown of their folder: no other file of it, and no bytecode of Python's, can have a part in a verdict."""
    return [os.path.join(JUDGE, name) for name in SEALED]


def seal() -> str:
    """The digest of the judge: the names and the bytes of the files that decide a verdict."""
    return _digest({os.path.basename(path): path for path in _judge()})


def _sealed(made: dict, maker: str) -> None:
    if made.get("seal") != seal():
        raise ArchJudgeError("the files of the judge (%s) are not those that prepared %s; prepare the maker's side again" % (JUDGE, maker))


def _drop(folder: str, *names: str) -> None:
    """Take away these files and folders of `folder`, those that are there."""
    for name in names:
        path = os.path.join(folder, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.unlink(path)


def _why(done: Boxed, is_engine: bool = False) -> str:
    """Why a step stopped, out of what it said: the last word of the judge's own scripts ("stopped: "), the lines in which a compiler or an engine names its error, or else the last lines."""
    if done.code == TIME_IS_UP:
        return "it did not end in %.0f s" % done.seconds
    lines = [line for line in done.text.splitlines() if line.strip()]
    marks = [at for at, line in enumerate(lines) if line.startswith("stopped: ")]
    if marks:
        said = "\n".join(lines[marks[-1]:])[len("stopped: "):]
    else:
        named = [line for line in lines if any(word in line.lower() for word in ("ggml_assert", "error", "missing", "failed", "unknown"))] if is_engine else []
        said = "\n".join(named[:3] or lines[-3:])[:1000]
    if done.code < 0:  # 9: the kernel, when there is no more memory; 15: systemd, to what is left of a scope in which the kernel did that
        said = "signal %d ended it%s\n%s" % (-done.code, " (it may use %g GiB of memory)" % MEMORY_GIB if done.code in (-9, -15) else "", said)
    return said.strip() or "exit code %d, and not a word" % done.code


def _one_line(text: str) -> str:
    return " ".join(text.split())[:600]


# ---------------------------------------------------------------- the engine

def engine(family: str = "llama-fm", checkout: str | None = None, build: str | None = None, note=print) -> Engine:
    """The build of a family of llama.cpp as the judge runs it. The first time for a build, two things are compiled for it (about half a minute, which `note` is told): the processors' library with GELU computed (exact_cpu.sh says
    why), and the tool that records the tensors. They are kept in `<lab>/archs/engine/<family>-<digest>/`, and `ENGINE.json`, written last, says that they are whole. `checkout` and `build` (a folder with `bin`) are the family's
    own when they are not given."""
    if family not in trees.FAMILIES and not (checkout and build):
        raise ArchJudgeError("there is no engine family %r; the families are %s" % (family, ", ".join(trees.FAMILIES)))
    checkout = os.path.realpath(checkout or trees.FAMILIES[family].checkout)
    build = os.path.realpath(build or os.path.join(trees.REPO_ROOT, "build-" + family, "vulkan"))  # the real folder: the name leads to another one after the next build
    for path in (os.path.join(checkout, "ggml"), os.path.join(build, "bin", "libllama.so"), os.path.join(build, "ggml", "src", "CMakeFiles", "ggml-cpu.dir")):  # the last: exact_cpu.sh links what the build compiled
        if not os.path.exists(path):
            raise ArchJudgeError("the engine %s is not built (%s is missing); run scripts/build-%s.sh" % (family, path, family))
    stamped = os.path.join(build, build_stamp.STAMP_FILE)
    made_of = [stamped] if os.path.exists(stamped) else [path for name in ("libllama.so", "libggml*.so") for path in glob.glob(os.path.join(glob.escape(build), "bin", name))]  # a build by hand has no stamp
    stamp = _digest({os.path.basename(path): path for path in (*made_of, os.path.join(JUDGE, "judge_tool.cpp"), os.path.join(JUDGE, "exact_cpu.sh"))})
    place = os.path.join(paths.lab_root(), "archs", "engine")
    folder = os.path.join(place, "%s-%s" % (family, stamp[:12]))
    found = Engine(family, checkout, build, "%s:%s" % (os.path.join(folder, "exact"), os.path.join(build, "bin")), os.path.join(folder, "judge_tool"), stamp)
    os.makedirs(place, exist_ok=True)
    lock = os.open(place, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with contextlib.suppress(OSError, ValueError), open(os.path.join(folder, "ENGINE.json"), encoding="utf-8") as handle:
            if json.load(handle) == asdict(found):
                return found
        note("overgear: compiling the judge's side of %s (about half a minute)" % family)
        _drop(place, os.path.basename(folder))
        os.makedirs(folder)
        for words, right in ((["bash", os.path.join(JUDGE, "exact_cpu.sh"), checkout, build, os.path.join(folder, "exact")], (0, 3)),  # 3: this llama.cpp has no table of GELU, its own library is exact
                             (["g++", "-O2", "-std=c++17", "-Wno-deprecated-declarations", os.path.join(JUDGE, "judge_tool.cpp"), "-I%s/include" % checkout, "-I%s/ggml/include" % checkout, "-L%s/bin" % build,
                               "-lllama", "-lggml", "-lggml-base", "-lggml-cpu", "-Wl,--enable-new-dtags", "-Wl,-rpath,%s/bin" % build, "-o", found.tool], (0,))):
            try:
                done = subprocess.run(words, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            except OSError as error:
                raise ArchJudgeError("the judge's side of %s cannot be compiled: %s" % (family, error)) from None
            if done.returncode not in right:
                raise ArchJudgeError("the judge's side of %s does not compile: %s; run scripts/build-%s.sh" % (family, _one_line(_why(Boxed(done.returncode, done.stdout, 0.0), True)), family))
        fsio.write_json(os.path.join(folder, "ENGINE.json"), asdict(found))
        return found
    finally:
        os.close(lock)


# ---------------------------------------------------------------- the maker's side, and the verdict

def _script(env: Environment, *words: str) -> list[str]:
    """A step of judge.py."""
    return [env.python, os.path.join(JUDGE, "judge.py"), *words]


def prepare(env: Environment, source: str, out: str, own_code: bool = False) -> dict:
    """The maker's side of an architecture, once: the two tiny models and what the maker's program gives for them, in the folder `out`. Returns the record of it, `out/MAKER.json`. `source` has the maker's config.json and, with
    `own_code`, his Python files: the program is then his own and not transformers' class of that name, and nobody but the user says that it may run. `ArchJudgeError` when the program does not compute a small model."""
    source, out = os.path.realpath(source), os.path.realpath(out)
    if not os.path.isfile(os.path.join(source, "config.json")):
        raise ArchJudgeError("there is no config.json of a model in %s" % source)
    sealed, log = seal(), os.path.join(out, "prepare.log")
    os.makedirs(out, exist_ok=True)
    _drop(out, MAKER, "prepare.log", "prepared.json", "ids.txt", *MODELS)
    done = box(_script(env, "prepare", source, out, *(["--own-code"] if own_code else [])), out, [*_judge(), source], env, timeout_s=len(MODELS) * STEP_S)
    try:
        if done.code:
            raise ArchJudgeError("the maker's program does not compute a small model: %s; all that it said is in %s" % (_one_line(_why(done)), log))
        with open(os.path.join(out, "prepared.json"), encoding="utf-8") as handle:
            said = json.load(handle)
        made = {"class": said["class"], "own_code": own_code, "transformers": env.transformers, "agree": said["agree"], "order": said["order"], "models": {name: said["models"][name] for name in MODELS}, "seal": sealed}
    except (ArchJudgeError, OSError, ValueError, KeyError, TypeError) as error:
        _drop(out, "prepared.json", "ids.txt", *MODELS)
        fsio.write_text(log, done.text + "\n")
        raise error if isinstance(error, ArchJudgeError) else ArchJudgeError("the maker's program left no numbers of a small model; all that it said is in %s" % log) from None
    _drop(out, "prepared.json")
    fsio.write_json(os.path.join(out, MAKER), made)
    return made


def _judged(env: Environment, engine: Engine, maker: str, name: str, table: str | None, out: str, libraries: str) -> dict:
    """What the judge says of one of the two models: the three steps of `verdict`, and the last two once more for the place of a mistake that is only made in pieces."""
    model, folder = os.path.join(maker, name), os.path.join(out, name)
    gguf, ids = os.path.join(folder, "model.gguf"), os.path.join(maker, "ids.txt")

    def stopped(step: str, done: Boxed) -> dict:
        fsio.write_text(os.path.join(out, step + ".log"), done.text + "\n")
        return {"passed": None, "step": step, "message": _why(done, step == "engine")}

    def compared(passes, eng: str) -> dict:
        flags = [word for each in passes for word in ("--pass", each)]
        os.makedirs(eng)
        # The variables hide every card from the libraries, as the box does: each of them looks for one when it is loaded.
        done = box(["/usr/bin/env", "LD_LIBRARY_PATH=" + libraries, "GGML_NO_BACKTRACE=1", "GGML_VK_VISIBLE_DEVICES=", "HIP_VISIBLE_DEVICES=", "ROCR_VISIBLE_DEVICES=-1", "CUDA_VISIBLE_DEVICES=",
                    engine.tool, "--model", gguf, "--ids", ids, "--out", eng, "--threads", THREADS, *flags], eng, [engine.tool, *libraries.split(":"), gguf, ids], timeout_s=STEP_S)
        if done.code:
            return stopped("engine", done)
        done = box(_script(env, "compare", model, eng, gguf, eng + ".json", *flags), folder, [*_judge(), model], env, timeout_s=STEP_S)
        if done.code:
            return stopped("comparison", done)
        with open(eng + ".json", encoding="utf-8") as handle:
            return json.load(handle)

    os.makedirs(folder)
    done = box(_script(env, "convert", engine.checkout, model, gguf, *(["--fm-table", table] if table else [])), folder, [*_judge(), engine.checkout, model, *([table] if table else [])], env, timeout_s=STEP_S)
    if done.code:
        return stopped("conversion", done)
    said = compared(PASSES, os.path.join(folder, "eng"))
    if said.get("closer"):
        closer = compared(said["closer"], os.path.join(folder, "closer"))
        if closer["passed"] is False:
            said.update({key: closer[key] for key in ("layer", "point", "message")})
    return said


def verdict(env: Environment, engine: Engine, maker: str, table: str | None, out: str, library: str | None = None) -> dict:
    """Whether the engine computes what the maker's program computes, on both tiny models: the record that is written as `out/VERDICT.json`. Three boxes for a model (the converter with `table`, or with the class that it has for
    the architecture when there is none; the engine; the comparison), and it ends with the first model that does not pass. `maker` is the folder that `prepare` wrote. `library`: a folder with another `libllama.so.1`, which stands
    in front of the engine's own. `passed` is None when a step stopped before there were numbers. `ArchJudgeError` when the judge is not the one that prepared the maker's side, at the start or at the end."""
    maker, out = os.path.realpath(maker), os.path.realpath(out)
    if maker == out:
        raise ArchJudgeError("a verdict would be written over the maker's side in %s; name another folder" % maker)
    try:
        with open(os.path.join(maker, MAKER), encoding="utf-8") as handle:
            made = json.load(handle)
    except (OSError, ValueError):
        raise ArchJudgeError("there is no maker's side in %s; prepare it first" % maker) from None
    _sealed(made, maker)
    started, of = time.monotonic(), {"table": None, "engine": engine.stamp, "seal": made["seal"]}
    if table is not None:  # read before the folder is emptied: it may be the one that the verdict before left there
        with open(table, "rb") as handle:
            content = handle.read()
    os.makedirs(out, exist_ok=True)
    _drop(out, VERDICT, "table.json", *(step + ".log" for step in STEPS), *MODELS)
    libraries = engine.library
    if table is not None:  # a copy: what is judged is what the record names
        table, of["table"] = os.path.join(out, "table.json"), hashlib.sha256(content).hexdigest()
        with open(table, "wb") as handle:
            handle.write(content)
    if library is not None:
        library = os.path.realpath(library)
        libraries = "%s:%s" % (library, libraries)
        with open(os.path.join(library, "libllama.so.1"), "rb") as handle:
            of["engine"] += "+" + hashlib.sha256(handle.read()).hexdigest()[:12]
    found = []
    for name in MODELS:
        found.append({"model": name, **_judged(env, engine, maker, name, table, out, libraries)})
        if found[-1]["passed"] is not True:
            break
    _sealed(made, maker)
    said = found[-1] if found[-1]["passed"] is not True else max(found, key=lambda one: one["error"] / one["limit"])  # of two that pass, the one nearest to its limit
    said = {"passed": said["passed"], "step": said["step"], "model": said["model"], **{key: said.get(key) for key in ("layer", "point", "message", "error", "limit")}, "unread": said.get("unread", {}), "ignored": said.get("ignored", {}),
            **of, "seconds": round(time.monotonic() - started, 1)}
    fsio.write_json(os.path.join(out, VERDICT), said)
    return said
