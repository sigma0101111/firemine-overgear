"""`checks`: a command with an expected outcome, the way overgear decides that a variant does what its change claims.

A check is a dict, and a model writes it, so `validate` refuses what it does not know (a typo in a key must not pass as "no
expectation"). Its keys:

- `name`: a safe file name (`[A-Za-z0-9][A-Za-z0-9._-]*`); the log is `<out_dir>/<name>.log` and `{out}` is `<out_dir>/<name>.out/`;
- `argv`: the command, a list of strings; the only required key besides `name`;
- `gpu` (default false): the check needs the GPU. This module only records it: whoever runs a `gpu` check holds the GPU first;
- `took_effect` (default false): the check must fail on the unchanged base and pass on a good change. `require_took_effect` is the rule
  that a list of checks holds one; the runner that tries a check on the base enforces the rest. A check that is not `took_effect` is a
  correctness check: it must pass on the unchanged base too (the runner tries it there, so that a check no variant can pass is found before
  the brain works);
- `base_exit` (only with `took_effect`): the exit code the check must give on the unchanged base. Any other exit code there (a build of a tool the
  check needs that failed, a command that was not found) is not the failure that proves a change took effect, and the runner refuses the job.
  Absent, any failure on the base will do. Only the runner's precheck on the base reads it: `run` does not;
- `base_stdout_matches` (only with `took_effect`): a regular expression that the output of the check on the unchanged base must match. A check that fails on the base
  by exiting at its own guard before it measured anything proves nothing about the measurement (the launch counter of 2026-12-13 exited 3 two seconds in, twice, and the
  brain then made three attempts at a check that could not count): with this key the base's run has to show the numbers it compares (`measure_problem`), and the runner
  refuses the job when it does not. Only the precheck reads it;
- `base_value` (only with `took_effect`): a regular expression with exactly one group, searched line by line in the output of the check on the unchanged base (`base_value_of`); what
  the group matched is the number the check measured there (the kernels a token launches, for a check of a change that launches fewer). The runner keeps the check's result on
  the base (`PRECHECK.json`) and gives that value to every later run of the check on a variant in the environment variable `OVERGEAR_BASE_VALUE` (`run`'s `base_value`), so
  that a check whose base side costs an engine run does not pay it for every attempt of the job; a check reads it and measures the base itself when it is not set. The run on the
  base itself is never given one, and the variable of the caller's own environment is taken out of every run;
- `sources`: paths of the repository, relative to its root (`engines/strata/bench/ktrace/ktrace.cpp`), of the programs and sources the check runs. A driver reads only its job's
  directory and cannot read the repository, so `code.new` copies them to `<job>/checks/<name>/`, together with the check's own script when it is an `sh -c` one (`script.sh`),
  and the task says where: a session that is told a check failed can see why. `run` does not read it;
- `timeout_s` (default `DEFAULT_TIMEOUT_S`): a positive integer;
- `env`: variables set over those that the launcher starts the engine of the variant's build with (`_build_env`), which are set over the environment of the caller. So a check of a Vulkan build of llama.cpp
  runs on the launcher's card and on the queue that its engines compute on, and says neither;
- `expect` (default `{"exit": 0}`): `exit` (an integer, default 0), `stdout_matches` (a regular expression that must match somewhere in the
  output) and `count` (`pattern` and `min` and/or `max`: how many times the pattern matches in the output). The output is stdout and
  stderr together, as the log holds them; patterns are searched line by line (`re.MULTILINE`). A check passes when every expectation holds.

In `argv` and in the values of `env`, these placeholders are filled before the command starts (anything else in braces stays as written,
so a regular expression or a shell expansion is safe): `{tree}`, the variant's worktree; `{build}`, its build directory; `{bin}`, the
directory of its `llama-server` (llama.cpp) or of its `strata` or `strata-q4` (Strata), where the other binaries of the build are;
`{base_bin}`, the same directory of the job's base variant (the pin with firemine's patches, which the runner builds once for the jobs of the same
base): in the check that the runner tries on the base itself it is `{bin}`, and a check run without a base variant cannot name it; `{base_tree}`, the worktree of the base
variant; `{diff}`, a file in `{out}` with the variant's change (the tree against its base, as `code diff` prints it; empty for the base itself); `{kernels}`, a file in
`{out}` with the kernels that the session named on the `Kernels:` line of its `OVERGEAR_DONE.md` (`KERNELS_FILE` beside the job's tree), one a line, empty for the base;
`{model:<id>}`, the path of a registered model, from the launcher's registry; `{repo}`, the root of the firemine repository, absolute (the
scripts and tools a check calls, as `{repo}/engines/strata/bench/ktrace`, wherever firemine is checked out); `{vulkan_device}`, Mesa's selector
of the card the launcher runs on (`config["gpu"]`, default 0: `firemine.engines.vulkan_device_of`, a PCI address with "!", which the launcher
sets as DRI_PRIME for every Vulkan build of llama.cpp, and the check of one has already); `{out}`, a fresh empty directory for this run. A placeholder
the variant, the registry or the machine cannot fill is a `CheckError` before anything runs.

The command runs with `{out}` as its working directory (a stray relative write lands there, not in the tree), no stdin, and in a process
group of its own. `run` stops that group before it returns, on every path (the command exited, timed out, or the caller was interrupted):
`arms.stop_group`, SIGTERM and then SIGKILL after `arms.KILL_GRACE_S`. A process the command left running (an engine under `sh -c`) would
hold the GPU after the verdict."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time

from firemine import engines
from firemine.registry import Registry
from overgear import arms, trees, variants
from overgear.common import is_int as _is_int

DEFAULT_TIMEOUT_S = 1800
KEYS = ("name", "argv", "gpu", "took_effect", "base_exit", "base_stdout_matches", "base_value", "sources", "timeout_s", "env", "expect")
# The environment variable that carries the value of `base_value` to a check that runs on a variant.
BASE_VALUE_ENV = "OVERGEAR_BASE_VALUE"
# What the session of a code job named on the `Kernels:` line of its `OVERGEAR_DONE.md`, one name a line, beside the job's tree (written by `overgear.code`).
KERNELS_FILE = "KERNELS.txt"
EXPECT_KEYS = ("exit", "stdout_matches", "count")
COUNT_KEYS = ("pattern", "min", "max")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_PLACEHOLDER = re.compile(r"\{(tree|build|bin|base_bin|base_tree|diff|kernels|repo|vulkan_device|out|model:[^{}]*)\}")
_REGEX_FLAGS = re.MULTILINE


class CheckError(ValueError):
    pass


def _regex(value, bad) -> str:
    if not isinstance(value, str):
        raise bad("must be a regular expression (a string)")
    try:
        re.compile(value, _REGEX_FLAGS)
    except re.error as error:
        raise bad(f"is not a regular expression: {error}") from None
    return value


def _bound(count: dict, key: str, bad):
    value = count[key]
    if not _is_int(value) or value < 0:
        raise bad(f"must be an integer of 0 or more, not {value!r}", f"expect.count.{key}")
    return value


def _validate_count(count, bad) -> dict:
    where = "expect.count"
    if not isinstance(count, dict):
        raise bad("must be a dict {pattern, min, max}", where)
    for key in count:
        if key not in COUNT_KEYS:
            raise bad(f"has the unknown key {key!r}; its keys are {', '.join(COUNT_KEYS)}", where)
    if "pattern" not in count:
        raise bad("needs a pattern", f"{where}.pattern")
    done = {"pattern": _regex(count["pattern"], lambda why: bad(why, f"{where}.pattern"))}
    for key in ("min", "max"):
        if key in count:
            done[key] = _bound(count, key, bad)
    if "min" not in done and "max" not in done:
        raise bad("needs a min or a max (without one it always passes)", where)
    if "min" in done and "max" in done and done["min"] > done["max"]:
        raise bad(f"has a min of {done['min']} above its max of {done['max']}", where)
    return done


def _validate_expect(expect, bad) -> dict:
    if not isinstance(expect, dict):
        raise bad("must be a dict {exit, stdout_matches, count}", "expect")
    for key in expect:
        if key not in EXPECT_KEYS:
            raise bad(f"has the unknown key {key!r}; its keys are {', '.join(EXPECT_KEYS)}", "expect")
    code = expect.get("exit", 0)
    if not _is_int(code):
        raise bad(f"must be an integer, not {code!r}", "expect.exit")
    done = {"exit": code}
    if "stdout_matches" in expect:
        done["stdout_matches"] = _regex(expect["stdout_matches"], lambda why: bad(why, "expect.stdout_matches"))
    if "count" in expect:
        done["count"] = _validate_count(expect["count"], bad)
    return done


def validate(check: dict) -> dict:
    """The check with every default filled in, as a new dict (the argument is not changed): a `CheckError` that names the bad key when
    it is not a check. Validating a validated check gives the same check."""
    if not isinstance(check, dict):
        raise CheckError(f"a check is a dict, not {type(check).__name__}")
    name = check.get("name")
    label = f"check {name!r}" if isinstance(name, str) and NAME.fullmatch(name) else "check"

    def bad(why: str, key: str | None = None) -> CheckError:
        return CheckError(f"{label}: key {key!r} {why}" if key else f"{label}: {why}")

    for key in check:
        if key not in KEYS:
            raise bad(f"has an unknown key {key!r}; the keys are {', '.join(KEYS)}")
    for key in ("name", "argv"):
        if key not in check:
            raise bad(f"needs the key {key!r}")
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise bad(f"must be a file name of [A-Za-z0-9][A-Za-z0-9._-]*, not {name!r}", "name")
    argv = check["argv"]
    if (not isinstance(argv, list) or not argv or not all(isinstance(word, str) and "\0" not in word for word in argv)
            or not argv[0]):
        raise bad("must be a list of strings (no NUL) with the command first", "argv")
    for key in ("gpu", "took_effect"):
        if not isinstance(check.get(key, False), bool):
            raise bad(f"must be true or false, not {check[key]!r}", key)
    if "base_exit" in check:
        if not _is_int(check["base_exit"]):
            raise bad(f"must be an integer (the exit code of the check on the base), not {check['base_exit']!r}", "base_exit")
        if check.get("took_effect") is not True:
            raise bad("is only for a check with took_effect (it is the exit code that check gives on the base)", "base_exit")
    if "base_stdout_matches" in check:
        _regex(check["base_stdout_matches"], lambda why: bad(why, "base_stdout_matches"))
        if check.get("took_effect") is not True:
            raise bad("is only for a check with took_effect (it is the proof that the check measured on the unchanged base, where it fails)", "base_stdout_matches")
    if "base_value" in check:
        pattern = _regex(check["base_value"], lambda why: bad(why, "base_value"))
        if check.get("took_effect") is not True:
            raise bad("is only for a check with took_effect (it is the number that check measures on the unchanged base, where it fails)", "base_value")
        if re.compile(pattern, _REGEX_FLAGS).groups != 1:
            raise bad("must have exactly one group, the value to take from the output of the check on the base", "base_value")
    sources = check.get("sources", [])
    if not isinstance(sources, list) or not all(isinstance(path, str) and path and "\0" not in path for path in sources):
        raise bad("must be a list of paths of the repository", "sources")
    for path in sources:
        if os.path.isabs(path) or ".." in path.split("/") or path != os.path.normpath(path):
            raise bad(f"names {path!r}: a path of the repository must be relative, without '..', as normalised (a/b/c)", "sources")
    if len(set(sources)) != len(sources):
        raise bad("names a path twice", "sources")
    timeout = check.get("timeout_s", DEFAULT_TIMEOUT_S)
    if not _is_int(timeout) or timeout < 1:
        raise bad(f"must be a whole number of seconds, 1 or more, not {timeout!r}", "timeout_s")
    env = check.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(key, str) and key and "=" not in key and "\0" not in key
                                            and isinstance(value, str) and "\0" not in value for key, value in env.items()):
        raise bad("must be a dict of strings, with names that are not empty and have no '='", "env")
    done = {"name": name, "argv": list(argv), "gpu": check.get("gpu", False), "took_effect": check.get("took_effect", False),
            "timeout_s": timeout, "env": dict(env), "expect": _validate_expect(check.get("expect", {}), bad)}
    for key in ("base_exit", "base_stdout_matches", "base_value"):  # only when named: a check without them keeps the dict it always had
        if key in check:
            done[key] = check[key]
    if sources:
        done["sources"] = list(sources)
    return done


def uses_base_bin(check: dict) -> bool:
    """Whether `{base_bin}` is in the `argv` or in a value of the `env` of the check (as `validate` returns it, or as written): the check needs the base variant."""
    return any("{base_bin}" in word for word in [*check["argv"], *check.get("env", {}).values()])


def require_took_effect(checks: list[dict]) -> None:
    """A job needs a check that can fail: `CheckError` when none of `checks` has `took_effect: True`."""
    if not any(check.get("took_effect") is True for check in checks):
        raise CheckError("no check that can fail: name one with took_effect")


def _binary_directory(variant: dict) -> str:
    """The directory of the variant's `llama-server` (llama.cpp) or `strata` and `strata-q4` (Strata): `{bin}`."""
    key = "server_bin" if trees.is_llama(variant.get("family")) else "exe"
    return os.path.dirname(variant["binaries"][key])


def _build_env(check: dict, variant: dict, config: dict) -> dict:
    """The variables that the launcher of `config` starts every program of the variant's build with (`LlamaAdapter.build_env`), a None for one that it removes: {} for a build of another engine than llama.cpp's, whose
    variables are in the run configuration of its server. `CheckError` for a build of llama.cpp that no engine of the launcher runs, and for a check that needs the card on a Vulkan build when nothing says which device
    is the launcher's: `Vulkan0` can be the integrated GPU."""
    family, flavour = variant.get("family"), variant.get("flavour")
    if not trees.is_llama(family):
        return {}
    engine = next((name for name, build in trees.LLAMA_ENGINES.items() if build == (family, flavour)), None)
    if engine is None or engine not in config.get("llama", {}):
        raise CheckError(f"check {check['name']}: the configuration has no engine of llama.cpp for a {family}/{flavour} build, so nothing says what the launcher starts one with")
    env = engines.llama_adapter(config, engine).build_env()
    if check["gpu"] and flavour == "vulkan" and "DRI_PRIME" not in env:
        raise CheckError(f"check {check['name']}: no AMD GPU {config.get('gpu', 0)} on this machine (`config[\"gpu\"]` is the launcher's card)")
    return env


class _Fill:
    """The placeholders of one run, each worked out when it is first used."""

    def __init__(self, variant: dict, config: dict, out: str, base_variant: dict | None = None):
        self.variant = variant
        self.base_variant = base_variant
        self.config = config
        self.out = out
        self.found: dict[str, str] = {}

    def __call__(self, text: str) -> str:
        return _PLACEHOLDER.sub(lambda match: self.value(match.group(1)), text)

    def value(self, token: str) -> str:
        if token not in self.found:
            self.found[token] = self.work_out(token)
        return self.found[token]

    def work_out(self, token: str) -> str:
        if token == "out":
            return self.out
        if token == "repo":
            return trees.REPO_ROOT
        if token == "vulkan_device":
            return self.vulkan_device()
        if token.startswith("model:"):
            return self.model(token[len("model:"):])
        if token == "base_bin":
            return self.base_bin()
        if token == "base_tree":
            return self.base_tree()
        if token == "diff":
            return self.diff()
        if token == "kernels":
            return self.kernels()
        try:
            if token == "tree":
                return self.variant["tree"]["dest"]
            if token == "build":
                return variants.build_dir(self.variant["id"])
            return _binary_directory(self.variant)  # token == "bin"
        except (KeyError, TypeError, variants.VariantError) as error:
            raise CheckError(f"{{{token}}}: the variant cannot give it ({error.__class__.__name__}: {error})") from None

    def base_bin(self) -> str:
        if self.base_variant is None:
            raise CheckError("{base_bin}: no base variant was given: only the runner of a code job, which builds the job's base, can fill it")
        try:
            return _binary_directory(self.base_variant)
        except (KeyError, TypeError) as error:
            raise CheckError(f"{{base_bin}}: the base variant cannot give it ({error.__class__.__name__}: {error})") from None

    def base_tree(self) -> str:
        if self.base_variant is None:
            raise CheckError("{base_tree}: no base variant was given: only the runner of a code job, which builds the job's base, can fill it")
        try:
            return self.base_variant["tree"]["dest"]
        except (KeyError, TypeError) as error:
            raise CheckError(f"{{base_tree}}: the base variant cannot give it ({error.__class__.__name__}: {error})") from None

    def diff(self) -> str:
        """The variant's change as a file of `{out}` (`change.diff`): the tree against its base commit, as `trees.diff` makes it. A base variant's is empty."""
        try:
            tree = self.variant["tree"]
            text = trees.diff(tree["dest"], tree["base_commit"])
        except (KeyError, TypeError, trees.TreeError) as error:
            raise CheckError(f"{{diff}}: the variant's change cannot be read ({error.__class__.__name__}: {error})") from None
        return self.written("change.diff", text)

    def kernels(self) -> str:
        """The kernels the session named, as a file of `{out}` (`kernels.txt`): the lines of `KERNELS_FILE` beside the variant's tree, none when there is no such file."""
        try:
            with open(os.path.join(os.path.dirname(self.variant["tree"]["dest"]), KERNELS_FILE), encoding="utf-8") as stream:
                text = stream.read()
        except FileNotFoundError:
            text = ""
        except (OSError, KeyError, TypeError) as error:
            raise CheckError(f"{{kernels}}: the kernels the session named cannot be read ({error.__class__.__name__}: {error})") from None
        return self.written("kernels.txt", text)

    def written(self, name: str, text: str) -> str:
        """The file `name` of `{out}` with `text` in it: the directory is made when it is not there."""
        os.makedirs(self.out, exist_ok=True)
        path = os.path.join(self.out, name)
        with open(path, "w", encoding="utf-8", errors="surrogateescape") as stream:
            stream.write(text)
        return path

    def vulkan_device(self) -> str:
        gpu = self.config.get("gpu", 0)
        selector = engines.vulkan_device_of(gpu)
        if not selector:
            raise CheckError(f"{{vulkan_device}}: no AMD GPU {gpu} on this machine (`config[\"gpu\"]` is the launcher's card)")
        return selector

    def model(self, model_id: str) -> str:
        data_dir = self.config.get("data_dir")
        if not data_dir:
            raise CheckError(f"{{model:{model_id}}}: the configuration has no data_dir, where the registry is")
        try:
            entry = Registry(data_dir).get(model_id)
        except (OSError, ValueError) as error:
            raise CheckError(f"{{model:{model_id}}}: cannot read the registry in {data_dir}: {error}") from None
        if entry is None:
            raise CheckError(f"{{model:{model_id}}}: no registered model {model_id!r}")
        return entry["path"]


def _fresh_directory(path: str) -> None:
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)
    os.mkdir(path)


def _problems(expect: dict, code: int, text: str) -> list[str]:
    problems = []
    if code != expect["exit"]:
        problems.append(f"exited {code}, expected {expect['exit']}")
    pattern = expect.get("stdout_matches")
    if pattern is not None and not re.search(pattern, text, _REGEX_FLAGS):
        problems.append(f"stdout_matches {pattern!r} matches nothing in the output")
    count = expect.get("count")
    if count is not None:
        found = sum(1 for _ in re.finditer(count["pattern"], text, _REGEX_FLAGS))
        if "min" in count and found < count["min"]:
            problems.append(f"count of {count['pattern']!r} is {found}, expected at least {count['min']}")
        if "max" in count and found > count["max"]:
            problems.append(f"count of {count['pattern']!r} is {found}, expected at most {count['max']}")
    return problems


def base_value_of(check: dict, result: dict) -> str | None:
    """What `check`'s `base_value` takes from the output of its run on the unchanged base (`result["log"]`, what `run` returned): the text the group of the expression matched, in the last
    line that matches (a check prints its numbers last). None when the check names no `base_value`, the log cannot be read or no line matches."""
    pattern = check.get("base_value")
    if pattern is None:
        return None
    try:
        with open(result["log"], encoding="utf-8", errors="replace") as stream:
            text = stream.read()
    except (OSError, TypeError):
        return None
    found = re.findall(pattern, text, _REGEX_FLAGS)
    return found[-1] if found else None


def measure_problem(check: dict, result: dict) -> str | None:
    """Why the run of `check` on the unchanged base proves nothing about the measurement it is for, None when it does (or the check names no `base_stdout_matches`):
    the output in `result["log"]` (what `run` returned) must match the check's `base_stdout_matches`, the numbers it compares. A check that fails on the base because it
    stopped at a guard of its own before it counted would otherwise be taken for one that measures and fails."""
    pattern = check.get("base_stdout_matches")
    if pattern is None:
        return None
    try:
        with open(result["log"], encoding="utf-8", errors="replace") as stream:
            text = stream.read()
    except (OSError, TypeError):
        return f"check {check['name']} has no log of its run on the base, so nothing shows that it measures there"
    if re.search(pattern, text, _REGEX_FLAGS):
        return None
    return f"check {check['name']} did not measure on the base: its output does not match {pattern!r} ({result['log']})"


def run(check: dict, variant: dict, config: dict, out_dir: str, on_start=None, base_variant: dict | None = None, base_value: str | None = None) -> dict:
    """Runs `check` against `variant` (a `VARIANT.json`) with `config` (firemine's configuration: `data_dir` is where the registry is) and
    writes the output to `<out_dir>/<name>.log`. Returns `{"name", "passed", "exit", "seconds", "log", "why"}`: `exit` is `None` and `why`
    says so when the command timed out (`timed out after N s`) or could not be started (then `seconds` is 0.0: the command never ran), `why` is `None` when the check passed, else the
    expectations that failed, joined by `; `. A check that is not valid, or a placeholder that cannot be filled, is a `CheckError` before
    anything runs. The command has the variables of `_build_env` and the check's own `env` over the caller's. `on_start(pgid)` is told the id of the command's process group once it runs (a caller that records it can stop the group when it is
    itself killed: the group outlives it). `base_variant` is the job's base variant (a `VARIANT.json` too), which `{base_bin}` names; the runner gives it
    for every check of a job, and the base itself for the check it tries on the base. `base_value` is what `base_value_of` took from the check's run on the base: the command has it in
    `OVERGEAR_BASE_VALUE` (a run given none has none, whatever the caller's environment says)."""
    check = validate(check)
    name = check["name"]
    out_dir = os.path.abspath(out_dir)
    log_path = os.path.join(out_dir, name + ".log")
    out = os.path.join(out_dir, name + ".out")
    os.makedirs(out_dir, exist_ok=True)
    _fresh_directory(out)  # before the placeholders are filled: `{diff}` and `{kernels}` are files in it
    fill = _Fill(variant, config, out, base_variant)
    argv = [fill(word) for word in check["argv"]]
    env = {**os.environ, BASE_VALUE_ENV: None, **_build_env(check, variant, config), **{key: fill(value) for key, value in check["env"].items()}}
    env = {key: value for key, value in env.items() if value is not None}
    if base_value is not None:
        env[BASE_VALUE_ENV] = base_value
    result = {"name": name, "passed": False, "exit": None, "seconds": 0.0, "log": log_path, "why": None}
    started = time.monotonic()
    with open(log_path, "wb") as log:
        try:
            process = subprocess.Popen(argv, env=env, cwd=out, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        except OSError as error:
            result["why"] = f"cannot run {argv[0]}: {error.strerror or error}"
            return result
        try:
            try:
                if on_start:
                    on_start(process.pid)
                result["exit"] = process.wait(timeout=check["timeout_s"])
            except subprocess.TimeoutExpired:
                result["why"] = f"timed out after {check['timeout_s']} s"
            result["seconds"] = round(time.monotonic() - started, 3)
        finally:
            arms.stop_group(process, arms.KILL_GRACE_S)  # the group of the command, whatever happened: no member is left holding the GPU
    if result["exit"] is not None:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            problems = _problems(check["expect"], result["exit"], handle.read())
        result["passed"] = not problems
        result["why"] = "; ".join(problems) or None
    return result
