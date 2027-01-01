"""`selfcheck`: the checks of a change to firemine's own source, and the walls that the code of a session runs behind.

A code job may correct overgear or the launcher (`trees.OWN`). Its tree is Python that a session wrote, and it is judged by running it on the machine that serves the user, with his account: so the tree's
code runs in a sandbox (`sandbox`, made by `bwrap`) that has the whole machine to read, one directory to write in, no card, no network, no process of the host to see or to signal, and none of the user's
credentials (`_hidden`). What a failed test prints goes into the next attempt's task, which the `claude` driver sends out. Without `bwrap` nothing runs. The builds of the engines, which run what a session
edited too, stand behind a thinner wall that hides the credentials and nothing else (`without_keys`, put in front of every build by `overgear.code.bounded_run`).

Run as `python3 -m overgear.selfcheck <command>`, from this repository or with it in `PYTHONPATH`: this repository's copy judges a tree, never the tree's own. The tree's code finds none of that
(`tree_env`): the packages it imports are the tree's. Each command prints what it found and exits with 0 (passed), 1 (failed), 2 (it cannot run: a mistake, or something of the machine, and no word on the
change) or 4 (what the unchanged base has to give in a check that a change must turn).

The checks that run tests judge each red test by its name (`red_tests`), and no module as a whole: a test that is red on the unchanged base too is no fault of the change. It is printed, for a person to look at,
and fails nothing. Newly red is what is red with the change and not without it. A test is red on the base when it is red there twice (`_again`), and a module that the machine ended there (`_machines_end`)
excuses only one that it ended in the tree too.

- `compile --tree T --commit C --out O`: every changed `.py` compiles, every changed `.json` parses, and nothing is newly red in the test modules of the change (`modules_of`). The base is the commit C, unpacked
  when a module is red. It is the build of the tree's variant (`variants.build`), and so the one way in which a session sees its tests run.
- `new-test --tree T --base B --diff F --out O`: the change brings a test that proves it. Its test modules run three times: in a copy of the base as it is, where each that the base has must run its tests (else
  nothing is proved: 2); in the copy with the change's `tests/` alone laid over it, where a test must be red that was not; and in the tree, where nothing may be newly red. 4 for a change with no test module.
  A test is red in the copy when it is red once more with its module alone (`_again`), and it is no proof when the machine ended the module (`_machines_end`): 2 when there is no other.
- `suites --tree T --base B --diff F --out O`: nothing is newly red in the modules of the launcher's and of overgear's tests, each a process of its own. One that failed runs once more alone and is then
  `flaky`, unless the change names it or it ran out of its time. What is red in the end runs in B too. The test modules that the change touches run once more as B has them, on the source of T
  (`_as_they_were`): no line that a change adds to an old test saves it. On the base itself (T is B) each runs once, and whatever is red passes. How many tests were skipped is said: those that need the user's
  systemd have none in the sandbox, on the base too.
- `replay --tree T --out O --clue ID --register PATH`: the tree's own `scripts/overgear clues replay` of the clue on the user's configuration (`real_config`); its words and its exit code are handed on
  as they are (0, 4, 5 for a clue that the tree does not judge any more, 6 for another one that it raises besides), and so is the signal that ended it, by which the runner knows the end of the machine.
- `found-tests --tree T --base B --tests F --names N --out O`: a change that is made again does right what a reader showed to be wrong in the one before. F is the test module that showed it (`overgear.review`) and N
  the tests in it that failed, with a comma between them. They run in a copy of T, and only one that fails by an assertion counts: one that ends in an error asks for a name of the change before, and says nothing of this
  one. The base itself passes: what was found was found in a change.
- `brain-start --tree T --base B --out O`: the launcher starts the brain (`claude_code.model`) with the same words from both trees: what `App.start_plan` and the adapter's `build_launch` give on a machine
  with nothing loaded. A difference is a failure, and so is a start that a side refuses. The start of the brain is what the user is served by, and it moves by a campaign's adoption alone.

The tree's code writes in `O/work` alone. What a check keeps (the log of each module, the copy of the base) is beside it in `O`, where that code can put nothing in its place, a link least of all."""

from __future__ import annotations

import argparse
import difflib
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from firemine import config as firemine_config
from firemine import hardware
from overgear import fsio, trees, variants

PASSED, FAILED, CANNOT_RUN, AS_THE_BASE = 0, 1, 2, 4
SUITES = ("launcher", "overgear")
MODULES_AT_ONCE = 8
# A module of the suites takes four minutes at most. One that hangs is stopped and has failed, under its name: a check that runs out of its own time is read as the machine's end (`code.MACHINE_SIGNALS`), which
# is no verdict on the change, and the change that made the test hang would be built and checked again as it is.
MODULE_TIMEOUT_S = 900.0
PROBE_TIMEOUT_S = 120.0
# How much of what a module printed is shown (all of it is in the module's log), and how much of a log is read for it.
TAIL_LINES = 40
TAIL_BYTES = 1 << 20
# How many red tests one line names.
TESTS_NAMED = 20
# The RAM that the system and the desktop hold on a machine with nothing loaded.
SYSTEM_RAM_MIB = 6 * 1024
# The credentials by the other way in, as variables: the launcher's key, the logins of Claude Code and of GitHub, the ssh agent.
KEY_VARIABLES = ("FIREMINE_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "SSH_AUTH_SOCK")
# Where other programs keep the user's logins, below his home: files with a password or a token, the keyring, the profiles of the browsers and of the programs that are one (their cookies are logins), and the
# assistants. Nothing of firemine is in them. One that is not on this machine costs nothing, and is hidden when it comes.
LOGINS = (".netrc", ".git-credentials", ".npmrc", ".pypirc", ".aws", ".docker", ".kube", ".cache/huggingface/token", ".cache/huggingface/stored_tokens", ".local/share/keyrings", ".local/share/kwalletd",
          ".mozilla", ".config/mozilla", ".config/chromium", ".config/google-chrome", ".config/google-chrome-for-testing", ".config/BraveSoftware",
          ".vscode-shared", ".config/Code", ".config/Cursor", ".config/Antigravity", ".config/Antigravity IDE", ".antigravity-ide", ".antigravity-ide-server", ".cursor",
          ".codex", ".copilot", ".gemini", ".qwen", ".config/opencode", ".local/share/opencode", ".claude-code-ui", ".cloudcli")
# The one test module that no tree has: a session writes it to show what a reader found in a change (`overgear.review`).
FOUND_FILE = "tests/overgear/test_found.py"
FOUND_MODULE = FOUND_FILE[:-len(".py")].replace("/", ".")
_TEST_FILE = re.compile(r"tests/(%s)/(test_\w+)\.py" % "|".join(SUITES))
# `unittest` has a part for each red test, under a line of 70 `=` that tells it from what the tests print, and one for all the tests that were to fail and passed. The stand-in that it makes for a module that
# does not import is no test.
_PARTS = re.compile(r"(?m)^(?=={70}$)")
_RED_TEST = re.compile(r"(?m)^(?:={70}\n(?:ERROR|FAIL)|UNEXPECTED SUCCESS): (?!\S+ \(unittest\.loader\._FailedTest\.)(.*)$")

# How each red test of a module ended, and its name without the class.
_ENDED = re.compile(r"(?m)^={70}\n(ERROR|FAIL): (\w+) \(")
RIGHT, WRONG, NO_WORD = "right", "wrong", "no word"  # what a test of `FOUND_FILE` says of the program (`run_found`)

# Reads the changed files, in the sandbox because a file that a session made may be a link to any other: prints the ones that are not right, and exits 1 when there is one.
_READ = """
import json, sys

broken = 0
for path in sys.argv[1:]:
    try:
        with open(path, "rb") as stream:
            data = stream.read()
        compile(data, path, "exec", dont_inherit=True) if path.endswith(".py") else json.loads(data)
    except Exception as error:
        print("%s: %s" % (path, error))
        broken = 1
sys.exit(broken)
"""
# The defaults of a tree's own configuration.
_DEFAULTS = """
import json
from firemine import config

print(json.dumps(config.defaults()))
"""
# The launch of the brain as a tree's own launcher makes it, on the hardware reading of the file it is given. The environment is what the launch changes in the launcher's own (null: removed).
_LAUNCH = """
import dataclasses, json, os, sys
from firemine import cli, config, httpd

with open(sys.argv[1], encoding="utf-8") as stream:
    reading = json.load(stream)
app = cli.local_app(config.load())
model = app.config["claude_code"]["model"]
entry = app.registry.get(model)
try:
    if entry is None or not entry.get("descriptor") or entry.get("error"):
        raise httpd.ApiError(404, "unknown_model", "no usable registered model %r" % model)
    plan = app.start_plan(entry, None, {}, reading)
    adapter = plan["adapter"]
    launch = dataclasses.asdict(adapter.build_launch(entry, plan["config"], adapter.port_base))
except httpd.ApiError as error:
    print(json.dumps({"refused": error.message}))
else:
    env = launch["env"]
    launch["env"] = {**{name: env.get(name) for name in {*env, *os.environ} if env.get(name) != os.environ.get(name)}, **launch.pop("env_set")}
    print(json.dumps({"engine": plan["engine"], "makes_room": plan["makes_room"], **launch}))
"""


class SelfcheckError(ValueError):
    """Something that keeps a check, or a build, from running at all: it says nothing of the change."""


# ------------------------------------------------------------------ the walls

def _hidden() -> dict[str, set[str]]:
    """Where the user's credentials are: each folder that one is in, with how the names begin that nobody behind a wall finds there. `.claude.` stands for `.claude`, for `.claude.json` and for the copies
    that are kept beside them. The credentials are ssh's and gpg's keys, the logins of Claude Code and of GitHub, and what the launcher has: its configuration, the file that `api_key_file` names, the
    secret of Claude Code's page, and the logins on other computers that it keeps open, which are sockets that ask for no key; and those of other programs (`LOGINS`). Of a link, its own name is hidden
    and so is what it leads to. What is not there yet is hidden by the first thing that is missing on its way, but for a login of another program whose folder is not there: `~/.cache`, where the builds
    write, is not made again for it. With a configuration that cannot be read the key's file is not known, and nothing runs."""
    home, config = os.path.expanduser("~"), firemine_config.default_config_file()
    try:
        configured = [firemine_config._from_file(config), firemine_config._from_env(os.environ)]
    except firemine_config.ConfigError as error:
        raise SelfcheckError("%s: the file of the launcher's API key is not known, so it cannot be hidden from the code of a session; correct it" % error) from None
    named = [os.path.join(home, name) for name in (".ssh", ".gnupg", ".claude", *(login for login in LOGINS if os.path.isdir(os.path.join(home, os.path.dirname(login)))))]
    named += [os.path.join(folder, name) for folder in (os.path.join(home, ".config"), os.environ.get("XDG_CONFIG_HOME")) if folder for name in ("gh", "firemine")]
    named += [config, *(source["api_key_file"] for source in configured if source.get("api_key_file"))]
    named += [os.path.join(source["state_dir"], name) for source in (firemine_config.defaults(), *configured) if source.get("state_dir") for name in ("claude-terminal.json", "ssh")]
    hidden = {}
    for path in named:
        path = os.path.abspath(os.path.expanduser(path))
        for folder, name in ((os.path.realpath(os.path.dirname(path)), os.path.basename(path)), os.path.split(os.path.realpath(path))):
            while not os.path.isdir(folder):
                folder, name = os.path.split(folder)
            hidden.setdefault(folder, {".tmp-"}).add(name + ".")  # `.tmp-`: what the launcher writes before it gives it the file's name (`jsonstore`)
    return hidden


def _is_hidden(path: str, hidden: dict[str, set[str]]) -> bool:
    """Whether `path`, or a folder that it is in, is one of `hidden`."""
    folder, name = os.path.split(path)
    return bool(name) and ((name + ".").startswith(tuple(hidden.get(folder, ()))) or _is_hidden(folder, hidden))


def _put_back(path: str, bind: str) -> list[str]:
    """The words of `bwrap` for an entry of a folder that is made again: a link is the same link, anything else is there by `bind`. None for what is gone by now, or cannot be looked at."""
    try:
        if os.path.islink(path):
            return ["--symlink", os.readlink(path), path]
        os.stat(path)
    except OSError:
        return []
    return [bind + "-try", path, path]


def _walls(bind: str, places: dict[str, list[str]]) -> list[str]:
    """The words of `bwrap` for the machine as `bind` shows it, with `places` (a path, and the words for what stands there instead) and without the user's credentials (`_hidden`). Nothing is mounted over
    a credential: a mount on a file goes away in every sandbox when the file is replaced by a rename, and so do Claude Code and the launcher write theirs. The folder that holds it is made again instead,
    in memory, and every other entry that it has now is put back in it. What the machine adds to the folder later does not show, under any name, and what the code adds to it goes away with the wall."""
    places, hidden, words = {"/": [bind, "/", "/"], **places}, _hidden(), []
    for place in sorted({*places, *hidden}):  # a folder comes before what is in it
        words += places.get(place, [])
        under = max((other for other in places if os.path.commonpath((other, place)) == other), key=len)
        if place not in hidden or _is_hidden(place, hidden) or not places[under][0].endswith("bind"):
            continue  # no credential is in it, or nothing of it shows
        try:
            entries = [os.path.join(place, name) for name in sorted(os.listdir(place))]
        except OSError:
            entries = []  # what cannot be listed cannot be put back
        words += ["--tmpfs", place, *(word for entry in entries if not _is_hidden(entry, hidden) for word in _put_back(entry, bind))]
        if bind == "--ro-bind":
            words += ["--remount-ro", place]
    return words


def _bwrap(*words: str) -> list[str]:
    """`bwrap` with the walls of `words`, up to the command that is run behind them. They are tried first: walls that are not there, or that the machine cannot make, are its lack and no verdict on what
    would have run behind them."""
    if shutil.which("bwrap") is None:
        raise SelfcheckError("bwrap is not installed, and the code of a session is not run without it; install bubblewrap")
    argv = ["bwrap", *words, "--"]
    tried = subprocess.run([*argv, "true"], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    if tried.returncode:
        raise SelfcheckError("bwrap cannot make the walls that the code of a session runs behind (%s); correct what it names" % tried.stderr.strip())
    return argv


def sandbox(tree: str, out: str) -> list[str]:
    """The words to put in front of a command that runs the code of `tree`: it reads the machine but for the user's credentials (`_hidden`), writes in `out` alone, and has no card, no network but a
    loopback of its own, no process but its own, a `/tmp` of its own and none of the sockets under `/run`, the user's systemd among them. What it leaves running ends with it. A sandbox starts inside a
    sandbox. `SelfcheckError` when there is no `bwrap`, or it cannot make these walls."""
    tree, out = os.path.realpath(tree), os.path.realpath(out)
    if (tree + os.sep).startswith(out + os.sep):
        raise SelfcheckError("the tree %s is in %s, where its code may write; give another directory to write in" % (tree, out))
    places = {"/dev": ["--dev", "/dev"], "/proc": ["--proc", "/proc"], "/tmp": ["--tmpfs", "/tmp"], "/run": ["--tmpfs", "/run"], tree: ["--ro-bind", tree, tree], out: ["--bind", out, out]}
    return _bwrap(*_walls("--ro-bind", places), "--unshare-net", "--unshare-pid", "--unshare-ipc", "--die-with-parent", "--chdir", tree)


def without_keys() -> list[str]:
    """The words to put in front of the build of an engine: the machine as it is, but for the user's credentials (`_hidden`, and the variables that carry one) and the runtime directory of his session,
    whose sockets (his systemd, his ssh and gpg agents) would read for the build what it cannot: the build has an empty one, where `ccache` writes. It sees the user's other processes, but `bwrap` gives it a
    user namespace of its own, for which their files and their environment (`/proc/<pid>/root`, `environ`) are closed. The build stays in the process group it is started in, and outlives an overgear that is
    killed, which `code.recover` counts on. `SelfcheckError` as `sandbox`."""
    runtime = "/run/user/%d" % os.getuid()
    return _bwrap(*_walls("--dev-bind", {runtime: ["--tmpfs", runtime]} if os.path.isdir(runtime) else {}), *(word for name in KEY_VARIABLES for word in ("--unsetenv", name)))


def exit_code(code: int) -> int:
    """The exit code of a command that ran behind `bwrap` as `subprocess` gives it for one that did not: `bwrap` ends with 128 + n when signal n ended the command, which is -n everywhere in overgear (the
    end of the machine is told by it, `code.MACHINE_SIGNALS`)."""
    return 128 - code if 128 < code <= 128 + signal.SIGRTMAX else code


def tree_env() -> dict[str, str]:
    """The environment that the code of a tree runs with: the caller's, without what would lead it out of the tree (`PYTHONPATH`) or keep it from finding its own packages, which are in its working directory
    (`PYTHONSAFEPATH`, which `jobs.submit` gives every job), what is the job's or the launcher's own (`OVERGEAR_*`, `FIREMINE_*`),
    the credentials (`ANTHROPIC_*`, `KEY_VARIABLES`) and `TMPDIR`, which names a directory that the sandbox does not have. It writes no bytecode: the tree is read-only."""
    dropped = ("PYTHONPATH", "PYTHONSAFEPATH", "TMPDIR", *KEY_VARIABLES)
    return {**{name: value for name, value in os.environ.items() if name not in dropped and not name.startswith(("ANTHROPIC_", "OVERGEAR_", "FIREMINE_"))}, "PYTHONDONTWRITEBYTECODE": "1"}


# ------------------------------------------------------------------ what a tree is run on

def _below(defaults: dict, roots: tuple) -> dict:
    """The entries of a configuration's defaults that are paths below one of `roots`, in the sections they are in."""
    found = {}
    for key, value in defaults.items():
        value = _below(value, roots) if isinstance(value, dict) else value
        if value and (isinstance(value, dict) or (isinstance(value, str) and value.startswith(roots))):
            found[key] = value
    return found


def real_config(out: str, defaults: dict | None = None) -> str:
    """Writes `out/config.json`, the launcher's configuration for the code of a tree that asks its matrix (`FIREMINE_CONFIG`), and returns its path. A tree has no `models/` and no builds beside it, where its
    own defaults would look for them. So the file is the user's configuration (his file, then his `FIREMINE_*` variables) over the defaults that are paths below this repository or in the data directory,
    written out: the models, the builds, the Python environments. No other default is in it: a tree that changes one must be seen to. The keys are left out, and the state and the data are directories of
    `out`, with copies of the registry, the benchmarks and the calibration, because the launcher writes the registry again when a change raises its version. `defaults` are the repository's when not given."""
    defaults = firemine_config.defaults() if defaults is None else defaults
    owner = firemine_config._merge(firemine_config._from_file(firemine_config.default_config_file()), firemine_config._from_env(os.environ))
    config = firemine_config._merge(_below(defaults, (firemine_config.REPO_ROOT + os.sep, defaults["data_dir"] + os.sep)), owner)
    data = os.path.join(out, "data")
    shutil.rmtree(data, ignore_errors=True)
    os.makedirs(data)
    for name in ("registry.json", "bench.json", "calibration.json"):
        source = os.path.join(os.path.expanduser(owner.get("data_dir") or defaults["data_dir"]), name)
        if os.path.isfile(source):
            shutil.copyfile(source, os.path.join(data, name))
    path = os.path.join(out, "config.json")
    fsio.write_json(path, {**config, "api_key": None, "api_key_file": None, "state_dir": os.path.join(out, "state"), "data_dir": data})
    return path


def _work(out: str) -> str:
    """The one directory of a check's `out` that the code of the tree may write in."""
    work = os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)
    return work


# ------------------------------------------------------------------ the test modules of a change

def changed_paths(diff: str) -> list[str]:
    """The paths that a diff (`trees.diff`) changes, as git reads them. Git is run at the root, where no repository's place in the tree of files can filter them."""
    if not diff.strip():
        return []
    done = trees._run("/", "apply", "--numstat", "-z", "-", text=diff)
    if done.returncode:
        raise SelfcheckError("the change is no patch that git reads (%s)" % done.stderr.strip())
    return [line.split("\t", 2)[2] for line in done.stdout.split("\0") if line]


def modules_of(paths: list[str], tree: str) -> list[str]:
    """The test modules that a change of `paths` names, those that `tree` has: a test module itself, `test_<x>` of the launcher's tests for `firemine/<x>.py` and `firemine/engines/<x>.py`, `test_<x>` of
    overgear's for `overgear/<x>.py` and for the files of `overgear/<x>/`, and overgear's `test_docs` for a document."""
    found = set()
    for path in paths:
        folder, name = os.path.split(path)
        stem, kind = os.path.splitext(name)
        if _TEST_FILE.fullmatch(path):
            found.add(path[:-len(".py")])
        elif folder in ("firemine", "firemine/engines") and kind == ".py":
            found.add("tests/launcher/test_" + stem)
        elif folder == "overgear" and kind == ".py":
            found.add("tests/overgear/test_" + stem)
        elif folder.startswith("overgear/"):
            found.add("tests/overgear/test_" + folder.split("/")[1])
        if kind == ".md":
            found.add("tests/overgear/test_docs")
    return sorted(module.replace("/", ".") for module in found if os.path.isfile(os.path.join(tree, module + ".py")))


def all_modules(tree: str, of: tuple[str, ...] = SUITES) -> list[str]:
    """Every test module of `tree`, the launcher's first."""
    return [os.path.relpath(path, tree)[:-len(".py")].replace(os.sep, ".") for suite in of for path in sorted(glob.glob(os.path.join(glob.escape(tree), "tests", suite, "test_*.py")))]


def run_module(tree: str, out: str, module: str) -> dict:
    """A test module of `tree`, run in the sandbox as a process of its own: `module`, `passed`, `exit` (its exit code as `subprocess` gives it, None when it did not end in `MODULE_TIMEOUT_S` and was
    stopped), `ran` and `skipped` (the numbers of tests), `text`, the end of what it printed (all of it is in `out/<module>.log`), and `red` (`red_tests`). A module that ran no test has not passed."""
    # The processes that a test starts share their bytecode in the sandbox's own /tmp, the tree being read-only. With none each of them compiles the sources again, and a job of overgear that a test waits
    # for takes 1.0 s of a processor to start and not 0.25 s. The module pays 0.4 s for it: Python looks there for the bytecode of its own library too. A colour, which the caller's environment can ask for,
    # would stand between `FAIL` and the name of the test.
    env = {**tree_env(), "PYTHONDONTWRITEBYTECODE": "", "PYTHONPYCACHEPREFIX": "/tmp/bytecode", "PYTHON_COLORS": "0"}
    # The code of the tree writes in `work` alone: the log at this path is still this file when that code has run, here and in `red_tests`.
    with open(os.path.join(out, module + ".log"), "w+b") as log:
        try:
            code = exit_code(subprocess.run([*sandbox(tree, _work(out)), sys.executable, "-m", "unittest", module], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            timeout=MODULE_TIMEOUT_S).returncode)
        except subprocess.TimeoutExpired:
            code = None
        end = log.seek(0, os.SEEK_END)
        if code is None:
            end += log.write(b"\nstopped: it did not end in %g s\n" % MODULE_TIMEOUT_S)
        log.seek(max(0, end - TAIL_BYTES))
        text = log.read().decode("utf-8", "replace")
    said = re.split(r"(?m)^Ran (\d+) tests? in ", text)  # a test may print such a line too: the last one is the module's
    ran, skipped = (int(said[-2]), re.search(r"\bskipped=(\d+)", said[-1])) if len(said) > 1 else (0, None)
    skipped = int(skipped[1]) if skipped else 0
    result = {"module": module, "passed": code == 0 and ran + skipped > 0, "exit": code, "ran": ran, "skipped": skipped, "text": text}
    return {**result, "red": red_tests(out, result)}


def red_tests(out: str, result: dict) -> set[str]:
    """What is red in a module that `run_module` ran, as `unittest` names it in the module's log: a test, a sub-test with the words that tell it from the others, the set-up of a class. The module's own name
    alone when that would not be all of it: the module does not import, it ran no test, or its exit code is not the one that `unittest` gives for a red test, because it did not end or something ended it."""
    if result["passed"]:
        return set()
    with open(os.path.join(out, result["module"] + ".log"), "rb") as log:
        named = set(_RED_TEST.findall(log.read().decode("utf-8", "replace")))
    return named if named and result["exit"] == 1 else {result["module"]}


def run_found(tree: str, out: str, names: list[str]) -> tuple[dict[str, str], str]:
    """(what each test of `names` in the `FOUND_FILE` of `tree` says of the program, the end of what the module printed): RIGHT when it passes, WRONG when an assertion of it fails, and NO_WORD when it ended in an error,
    of its own or of the program, which nobody told apart. NO_WORD for all of them when no test of the module could run."""
    result = run_module(tree, out, FOUND_MODULE)
    if result["passed"]:
        return dict.fromkeys(names, RIGHT), result["text"]
    with open(os.path.join(out, FOUND_MODULE + ".log"), "rb") as log:
        ended = _ENDED.findall(log.read().decode("utf-8", "replace"))
    failed, broken = ({name for how, name in ended if how == kind} for kind in ("FAIL", "ERROR"))
    whole = FOUND_MODULE in result["red"] or any(not name.startswith("test") for name in broken)  # it does not import, it did not end, or what is set up for a class failed
    return {name: WRONG if name in failed else NO_WORD if whole or name in broken else RIGHT for name in names}, result["text"]


def _beside(tree: str, out: str, modules: list[str]) -> list[dict]:
    """Each of `modules` once, some of them at the same time."""
    with ThreadPoolExecutor(min(MODULES_AT_ONCE, variants.build_jobs())) as pool:
        return list(pool.map(lambda module: run_module(tree, out, module), modules))


def _again(tree: str, out: str, result: dict, both: bool = False) -> dict:
    """What a module gives in the end: its `result`, or, when it failed, that of a second run, alone, because a test can fail for the other work of the machine: red is then what was red both times. When the two
    runs share no red test, what is red in the second counts in the tree of a change, where that is the strict side. With `both` it does not: a test that was red once would excuse, on the base, the change that
    breaks it for good, and would be the proof in the copy of `new-test`. The module's own name counts in every case: a second run that can name no test (`red_tests`) says of none that it passes. One that ran
    out of its time is not run again: a second run takes as long, and a check of all the modules has the time for few of them."""
    if result["passed"] or result["exit"] is None:
        return result
    again = run_module(tree, out, result["module"])
    return {**again, "red": again["red"] & result["red"] or (again["red"] & {again["module"]} if both else again["red"])}


def _on_base(base: str, out: str, results: list[dict]) -> list[dict]:
    """The modules of `results` where something is red, run in the unchanged base, with their logs in `out/base`. One that the base does not have is not asked for there: `unittest` says of it what it says of
    a module that does not import, and the change's own would pass for an old fault."""
    kept = os.path.join(out, "base")
    os.makedirs(kept, exist_ok=True)
    modules = sorted({result["module"] for result in results if result["red"] and os.path.isfile(os.path.join(base, *result["module"].split(".")) + ".py")})
    return [_again(base, kept, result, both=True) for result in _beside(base, kept, modules)]


def _copy_of(tree: str, copy: str, *without: str) -> None:
    """Makes `copy` anew, a copy of `tree` but for `without`. It has a `.git`, for the tests that ask git about the tree they are in, and nothing that git ignores: that is no part of a change, and can be a folder of
    models."""
    ignored = trees._git(tree, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory").split("\0")
    left_out = {os.path.join(tree, name.rstrip("/")) for name in (*without, *ignored)}
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(tree, copy, symlinks=True, ignore=lambda folder, names: [name for name in names if os.path.join(folder, name) in left_out])


def _as_they_were(tree: str, base: str, out: str, paths: list[str]) -> list[dict]:
    """The test modules that a change of `paths` touches, run once more as the base has them: in a copy of `tree` with the `tests/` of `base`, with their logs in `out/old`. A test that was there loses no line
    (`codejudge._judge_edits`), so what an added line has it expect, or turns off, is red here when the change breaks it. An `__init__.py` of the tests runs before every module: a change of one touches them all. A
    module that the machine ended (`_machines_end`) is no verdict: it is named, for a person to look at, and left out."""
    every = any(path.startswith("tests/") and os.path.basename(path) == "__init__.py" for path in paths)
    modules = all_modules(base) if every else modules_of([path for path in paths if _TEST_FILE.fullmatch(path)], base)
    if not modules:
        return []
    kept = os.path.join(out, "old")
    copy = os.path.join(kept, "tree")
    try:
        _copy_of(tree, copy, "tests")
        shutil.copytree(os.path.join(base, "tests"), os.path.join(copy, "tests"), symlinks=True)
        results = [_again(copy, kept, result) for result in _beside(copy, kept, modules)]
    finally:
        shutil.rmtree(copy, ignore_errors=True)
    ended = [result for result in results if _machines_end(result)]
    if ended:
        print("the machine ended it with the tests as they were, which says nothing of the change: %s" % _names(ended))
    return [{**result, "red": {name.replace(copy, tree) for name in result["red"]}} for result in results if not _machines_end(result)]


def _known(results: list[dict], base: str, tree: str) -> dict[str, dict]:
    """The modules of `base` that ran, by name, with what is red in them as the same tests are called in `tree`: a sub-test can show a path of the tree that it runs in."""
    return {result["module"]: {**result, "red": {name.replace(base, tree) for name in result["red"]}} for result in results}


def _newly_red(results: list[dict], known: dict[str, dict]) -> list[dict]:
    """The modules of `results` where something is red that is not red in the `known` one, each with that alone: in `red`, and in `text`, when more is red in it, the parts of those tests. A known module that
    the machine ended (`_machines_end`) excuses only one that it ended here too: a module that the change keeps from importing is red by the same name, its own."""
    found = []
    for result in results:
        base = known.get(result["module"])
        red = result["red"] - base["red"] if base and (_machines_end(result) or not _machines_end(base)) else result["red"]
        parts = [] if red == result["red"] else [part for part in _PARTS.split(result["text"]) if red.intersection(_RED_TEST.findall(part))]
        if red:
            found.append({**result, "red": red, "text": "".join(parts) or result["text"]})
    return found


def _machines_end(result: dict) -> bool:
    """Whether the machine ended the module, and no test of it: it ran out of its time, or was killed, as by the guard of the memory (`code.MACHINE_SIGNALS`)."""
    return result["exit"] in (None, -signal.SIGKILL, -signal.SIGTERM)


def _names(results: list[dict]) -> str:
    return ", ".join(result["module"] for result in results)


def _all_red(results: list[dict]) -> set[str]:
    return set().union(*(result["red"] for result in results))


def _listed(red: set[str]) -> str:
    """Red tests in one line, the first `TESTS_NAMED` of them. The words of a sub-test have commas, so `; ` stands between two."""
    more = len(red) - TESTS_NAMED
    return "; ".join(sorted(red)[:TESTS_NAMED] + (["and %d more" % more] if more > 0 else []))


def _show(results: list[dict]) -> None:
    """The end of what each module printed, under its name."""
    for result in results:
        print("%s:\n%s\n" % (result["module"], "\n".join(result["text"].rstrip().splitlines()[-TAIL_LINES:])))


def _summary(what: str, results: list[dict], known: dict[str, dict], more: str = "", old: tuple | list = ()) -> int:
    """The last lines of a check that ran modules, after the end of what the ones with something newly red printed, and the exit code of it. `known` is what is red on the base (`_known`), and `old` what the
    old tests gave as they were (`_as_they_were`): what is newly red there is newly red, and is shown when it is not so in `results`."""
    failed, before = _newly_red(results, known), _newly_red(old, known)
    red, were = _all_red(failed), _all_red(before)
    _show([*failed, *({**result, "module": result["module"] + " as it was"} for result in before if result["red"] - red)])
    red |= were
    both = _all_red([*results, *old]) - red
    if both:
        print("red on the base too, for a person to look at: %s" % _listed(both))
    if were:
        print("red with the tests as they were: %s" % _listed(were))
    print("%d modules%s, %d tests, %d skipped%s: %d newly red%s" % (len(results), what, sum(result["ran"] for result in results), sum(result["skipped"] for result in results), more, len(red),
                                                                    ": " + _listed(red) if red else ""))
    return FAILED if red else PASSED


# ------------------------------------------------------------------ the checks

def compile_change(tree: str, commit: str, out: str) -> int:
    paths = changed_paths(trees.diff(tree, commit))
    if not paths:
        print("nothing is changed")
        return PASSED
    there = [path for path in paths if path.endswith((".py", ".json")) and os.path.lexists(os.path.join(tree, path))]
    read = subprocess.run([*sandbox(tree, _work(out)), sys.executable, "-I", "-B", "-c", _READ, *there], env=tree_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace")
    print(read.stdout, end="")
    if read.returncode:
        return FAILED
    results = [run_module(tree, out, module) for module in modules_of(paths, tree)]
    return _summary(" of the change", results, _known_at(tree, commit, out, results) if _all_red(results) else {})


def _known_at(tree: str, commit: str, out: str, results: list[dict]) -> dict[str, dict]:
    """What is red on the base in the modules of `results`, for a check that is given a commit and no tree of it: its files are put in `out/base/tree`, and taken away again. They are no repository: a test
    that asks git about the tree that it is in is red there, whatever the change does, and `suites` judges it, whose base is a worktree."""
    base = os.path.join(out, "base", "tree")
    shutil.rmtree(base, ignore_errors=True)
    try:
        trees.files_of(tree, commit, base)
        return _known(_on_base(base, out, results), base, tree)
    finally:
        shutil.rmtree(base, ignore_errors=True)


def new_test(tree: str, base: str, diff: str, out: str) -> int:
    paths = [path for path in changed_paths(_text(diff)) if _TEST_FILE.fullmatch(path)]
    modules = modules_of(paths, tree)
    if not modules:
        print("no test in the change")
        return AS_THE_BASE
    copy = os.path.join(out, "base")
    shutil.rmtree(copy, ignore_errors=True)
    try:
        shutil.copytree(base, copy, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        before = [_again(copy, out, run_module(copy, out, module), both=True) for module in modules_of(paths, copy)]
        broken = [result for result in before if result["module"] in result["red"]]  # none of its tests can be named: one that is red with the change's tests may have been so before
        if broken:
            _show(broken)
            print("fails on the base as it is, so nothing is proved: %s" % _names(broken))
            return CANNOT_RUN
        laid = trees.run_exact([*trees._GIT, "-C", copy, "apply", "--whitespace=nowarn", "--include=tests/*", "-"], {**trees._environment(), "GIT_CEILING_DIRECTORIES": out}, _text(diff))
        if laid.returncode:
            print("the tests of the change do not apply to the base: %s" % laid.stderr.strip())
            return CANNOT_RUN
        without = _newly_red([_again(copy, out, run_module(copy, out, module), both=True) for module in modules], _known(before, copy, copy))
    finally:
        shutil.rmtree(copy, ignore_errors=True)
    proof = [result for result in without if not _machines_end(result)]
    if without and not proof:
        _show(without)
        print("the machine ended it without the change, so nothing is proved (a test that can hang or fill the memory needs a limit of its own): %s" % _names(without))
        return CANNOT_RUN
    if not proof:
        print("passes without the change: %s" % ", ".join(modules))
        return FAILED
    failed = _newly_red([run_module(tree, out, module) for module in modules], _known(before, copy, tree))
    if failed:
        _show(failed)
        print("fails with the change: %s" % _listed(_all_red(failed)))
        return FAILED
    _show(proof)
    print("fails without the change and passes with it: %s" % _listed(_all_red(proof)))
    return PASSED


def suites(tree: str, base: str, diff: str, out: str) -> int:
    modules = all_modules(tree)
    if not modules:
        raise SelfcheckError("%s has no test module in %s" % (tree, " and ".join("tests/" + suite for suite in SUITES)))
    results = _beside(tree, out, modules)
    if tree == base:  # where the runner tries the check before a driver works (`batch`): whatever is red here is red without a change
        if all(result["red"] == {result["module"]} for result in results):  # every failure of a change would be an old one
            _show(results[:1])
            raise SelfcheckError("none of the %d test modules of %s runs a test, so they say nothing of a change; correct what the first of them prints" % (len(results), tree))
        return _summary("", results, _known(results, base, tree))
    paths = changed_paths(_text(diff))
    changed, flaky = modules_of(paths, tree), 0
    for index, result in enumerate(results):
        if result["passed"] or result["module"] in changed:
            continue
        results[index] = again = _again(tree, out, result)
        if again["passed"]:
            _show([result])
            print("%s: flaky: it failed beside the others and passed alone" % result["module"])
            flaky += 1
    old = _as_they_were(tree, base, out, paths)
    return _summary("", results, _known(_on_base(base, out, [*results, *old]), base, tree), ", %d flaky" % flaky, old)


def replay(tree: str, out: str, clue: str, register: str) -> int:
    work = _work(out)
    copy = os.path.join(work, "register.json")
    fsio.write_text(copy, _text(register))
    done = subprocess.run([*sandbox(tree, work), os.path.join(tree, "scripts", "overgear"), "clues", "replay", clue, "--register", copy],
                          env={**tree_env(), "PYTHON": sys.executable, "FIREMINE_CONFIG": real_config(work)}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace")
    print(done.stdout, end="")
    return exit_code(done.returncode)


def found_tests(tree: str, base: str, tests: str, names: str, out: str) -> int:
    if tree == base:
        print("the base has no change that a reader could find something in")
        return PASSED
    copy, kept = os.path.join(out, "tree"), os.path.join(out, "found")
    os.makedirs(kept, exist_ok=True)
    try:
        _copy_of(tree, copy)
        os.makedirs(os.path.join(copy, os.path.dirname(FOUND_FILE)), exist_ok=True)
        shutil.copyfile(tests, os.path.join(copy, FOUND_FILE))
        says, printed = run_found(copy, kept, names.split(","))
    finally:
        shutil.rmtree(copy, ignore_errors=True)
    wrong, silent = (sorted(name for name, word in says.items() if word == each) for each in (WRONG, NO_WORD))
    if wrong or silent:
        print("\n".join(printed.rstrip().splitlines()[-TAIL_LINES:]))
    if silent:
        print("cannot be asked of this change, for a person to look at: %s" % ", ".join(silent))
    print("still wrong, as in the change before: %s" % ", ".join(wrong) if wrong else "nothing that was found in the change before is wrong in this one")
    return FAILED if wrong else PASSED


class _NoStart(Exception):
    """A side that gives no launch to compare, as the sentence that says so."""


def _ask(side: str, tree: str, work: str, program: str, *words: str, **env: str) -> str:
    """The last line of what `program` prints, which runs the code of a side's tree; `_NoStart` with its words when it fails."""
    try:
        done = subprocess.run([*sandbox(tree, work), sys.executable, "-c", program, *words], env={**tree_env(), **env}, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                              timeout=PROBE_TIMEOUT_S)
        why = done.stderr.rstrip()
    except subprocess.TimeoutExpired:
        done, why = None, "it did not end in %g s" % PROBE_TIMEOUT_S
    if done is None or done.returncode or not done.stdout.strip():
        raise _NoStart("the %s does not plan the start:\n%s" % (side, "\n".join(why.splitlines()[-TAIL_LINES:])))
    return done.stdout.splitlines()[-1]


def _start(side: str, tree: str, work: str, reading: str) -> str:
    """The launch of the brain as the launcher of a side's tree makes it, as text with a word on each line; `_NoStart` when it makes none. The paths of the tree and of the side's own directory are taken out of
    the words, because no two trees have the same ones; the files of the tree that the words name are there by their content, which a change may edit where it is."""
    home, repository = os.path.join(work, side), firemine_config.REPO_ROOT
    # A tree's defaults say where the builds and the models are beside it: they are looked for beside the repository, where the change would find them once it is landed.
    defaults = json.loads(_moved(json.loads(_ask(side, tree, work, _DEFAULTS)), {tree: repository}))
    shutil.rmtree(home, ignore_errors=True)
    os.makedirs(home)
    launch = json.loads(_ask(side, tree, work, _LAUNCH, reading, FIREMINE_CONFIG=real_config(home, defaults)))
    if "refused" in launch:
        raise _NoStart("the start is refused on the %s: %s" % (side, launch["refused"]))
    launch["files"] = {path: _parsed(text) for path, text in launch["files"].items()}  # a run configuration: its words on lines of their own
    text = _moved(launch, {home: "<out>", tree: "<tree>"})
    named = {name for root in ("<tree>", repository) for name in re.findall(re.escape(root) + r'/([^"]+)"', text) if os.path.isfile(os.path.join(tree, name))}
    return "\n".join([text, *("%s %s" % (fsio.sha256_of(os.path.join(tree, name)), name) for name in sorted(named))])


def _parsed(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text.splitlines()


def _moved(data: dict, places: dict[str, str]) -> str:
    """`data` as JSON, a word on each line, with other names for the directories `places` wherever a path begins with one."""
    text = json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False)
    for directory, name in places.items():
        text = re.sub(re.escape(directory) + r'(?=[/"])', lambda found: name, text)
    return text


def brain_start(tree: str, base: str, out: str, root: str = "/") -> int:
    """`root` is where the machine is read (`hardware.probe`): the tests have one of their own."""
    work = _work(out)
    owner = firemine_config.load(env={}, file_path=real_config(work))
    brain = owner["claude_code"]["model"]
    if not brain:
        print("no brain is configured (claude_code.model): there is no start to move")
        return PASSED
    # One reading for both, of a machine with nothing loaded: a check runs right after a session of the local driver, whose brain still fills the card, and both trees would refuse the start alike.
    found = hardware.probe(root, owner["rocm_path"])
    reading = os.path.join(work, "hardware.json")
    fsio.write_json(reading, {**found, "gpus": [{**gpu, "vram_used_mib": 0} for gpu in found["gpus"]], "ram_available_mib": found["ram_total_mib"] - SYSTEM_RAM_MIB})
    starts = []
    for side, directory in (("base", base), ("tree", tree)):
        try:
            starts.append(_start(side, directory, work, reading))
        except _NoStart as reason:
            print(reason)
    if len(starts) < 2:
        return FAILED
    if starts[0] != starts[1]:
        print("\n".join(difflib.unified_diff(starts[0].splitlines(), starts[1].splitlines(), "the base", "the tree", lineterm="")))
        print("the change moves the start of the brain %s (- as the base starts it, + as the tree does)" % brain)
        return FAILED
    print(starts[0])
    print("the brain %s starts the same way from both trees" % brain)
    return PASSED


# ------------------------------------------------------------------ the command line

def _text(path: str) -> str:
    """A diff or a register, byte for byte (`trees.run_exact`)."""
    with open(path, encoding="utf-8", errors="surrogateescape", newline="") as handle:
        return handle.read()


_COMMANDS = {"compile": (compile_change, ("tree", "commit", "out"), "the changed files compile and parse, and no test is newly red in the test modules of the change"),
             "new-test": (new_test, ("tree", "base", "diff", "out"), "the change brings a test that fails without it"),
             "suites": (suites, ("tree", "base", "diff", "out"), "no test of the tree is newly red, nor an old one as it was"),
             "replay": (replay, ("tree", "out", "clue", "register"), "the tree's own `clues replay` of a clue"),
             "found-tests": (found_tests, ("tree", "base", "tests", "names", "out"), "what a reader showed to be wrong in the change before is right in this one"),
             "brain-start": (brain_start, ("tree", "base", "out"), "the launcher starts the brain with the same words from both trees")}
_OPTIONS = {"tree": "the tree of the change", "base": "the unchanged base, as a tree", "commit": "the commit that the change is based on", "diff": "the file with the change as a diff",
            "tests": "the test module that showed what was wrong", "names": "the tests in it that failed, with a comma between them",
            "out": "the directory that the check writes in; it is made", "clue": "the clue's id", "register": "the file with the clue"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m overgear.selfcheck", description="the checks of a change to firemine's own source, run in a sandbox")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, (_, options, what) in _COMMANDS.items():
        command = commands.add_parser(name, help=what, description=what)
        for option in options:
            command.add_argument("--" + option, required=True, help=_OPTIONS[option])
    given = vars(parser.parse_args(argv))
    run = _COMMANDS[given.pop("command")][0]
    given.update({name: os.path.realpath(value) for name, value in given.items() if name not in ("commit", "clue", "names")})
    try:
        os.makedirs(given["out"], exist_ok=True)
        return run(**given)
    except (SelfcheckError, trees.TreeError, firemine_config.ConfigError, OSError) as error:
        print("selfcheck: %s" % error)
        return CANNOT_RUN


if __name__ == "__main__":
    ended = main()
    if ended < 0:  # what the check ran was ended by a signal: this process ends by it too, because no exit code is negative and who runs the check tells the machine's end by the signal (`exit_code`)
        sys.stdout.flush()
        os.kill(os.getpid(), -ended)
    sys.exit(ended)
