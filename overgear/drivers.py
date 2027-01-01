"""The drivers of a code job: the headless Claude Code session that works on its tree, as a command line, an environment and a directory.

A code job's attempt is one fresh Claude Code session (`claude -p`) with the job's `TASK.md` as its prompt. Two drivers can run it:

- `local`: the brain, the registered model `claude_code.model` of the launcher's configuration, or the model that `local_models` gives to the job's kind (`brain`),
  through `scripts/firemine claude`, which points Claude Code at the launcher's `/v1` and sets every variable of that (`--no-skip-permissions` keeps the user's
  `claude_code.skip_permissions` from adding `--dangerously-skip-permissions`, as `overgear exec` does; `--no-memory` turns Claude Code's memory off: its folder is named after the job's directory and
  stands in the system text, so with a memory no job's prompt begins as another's and the engine reads the 12,000 tokens of that text and of the tools again for each session);
- `claude`: Claude itself, `claude_code.bin` (else `claude` on the search path) on the model `config["overgear"]["claude_model"]`, started
  directly, because `firemine claude` always points Claude Code at the launcher.

`session` only builds what a runner starts: `(argv, env, cwd)`. It starts nothing, takes no lock and calls no model. Both drivers get the same
rights, and `--permission-mode=dontAsk` makes every tool call that the list does not pre-approve a refusal (the default mode here is `auto`, whose
classifier lets commands it judges safe run): they read and search (`Read`, `Grep`, `Glob`) the job's directory (the tree, `TASK.md`, the attempts), edit
(`Edit`, which Claude Code applies to every tool that edits a file, `Write` included) only under the job's tree and the one file the session ends with,
`OVERGEAR_DONE.md`, in the job's directory (outside the tree, so it never enters the diff), and run only the two commands `scripts/overgear code build <id>`
and `scripts/overgear code diff <id>`. The rules are absolute: the session's directory is the job's, not the repository's. Claude Code writes an absolute
path in a rule with two slashes, `Edit(//abs/path/**)`. The list has no bare `Read`, `Grep` or `Glob` (each rule names the job's directory), no `Write` rule
(Claude Code ignores one and says so on stderr) and no `git`: the session's diff is `code diff`. What `code build` runs is the tree's own build (CMake, a
compiler, the tree's tests), so an edit of the session runs when it builds.

A session does not read what holds the answer of an exam: the patches in this repository (`scripts/<family>-patches`), the variants of the lab
(`<lab>/variants/<exam>-answer/tree`, the answer built) and the object store that the worktrees share with the engine checkout, where `git log --all`
lists the commit of every worktree, an answer's tree among them. The allow list does not open them (it names only the job's directory); they are also
denied by name (`--disallowedTools=`, which beats an allow and which Claude Code applies to `Grep` and `Glob` as well): `Read` of this repository and of
`<lab>/variants/`, every `git` command (`Bash(git:*)`), and `Edit` of the tree's `.git` link file (which names the checkout's git directory),
so that a later widening of the allow list cannot open them. The denial is one flag that carries what `firemine claude` denies already (`Agent,Workflow`, the
subagents: `opencode.claude_code_flags`) with those rules: the `claude` driver's own flags are merged into it, and the `local` driver's
`firemine claude` adds its flag before the arguments after `--`, so the one here, which has the whole list, loses nothing whether Claude Code adds a
repeated option to the first or replaces it. What the denial does not cover is in RULES.md, the last section.

The environment is the caller's without what points Claude Code at another endpoint or ties it to the session it was started from. A batch that
the user starts from a Claude Code session, or from a `firemine claude` one, inherits `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`,
`ANTHROPIC_MODEL` and the rest of that, and the markers of that session (`CLAUDECODE`, `CLAUDE_CODE_CHILD_SESSION`, which turns transcript saving
off, the session id, the messaging socket, and the settings `firemine claude` makes for the local engine: `CLAUDE_CODE_MAX_CONTEXT_TOKENS`,
`CLAUDE_CODE_ATTRIBUTION_HEADER`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`). Left in, they would send the `claude` driver's work to the local engine
and make it a child of that session. Both drivers lose every `ANTHROPIC_*` variable. The `claude` driver also loses what `firemine claude`
removes (`opencode.claude_session_variables`) except what the real Claude needs to sign in and to pick its provider (`CLAUDE_CODE_OAUTH_TOKEN`,
`CLAUDE_CODE_USE_*`), and it gets `firemine claude`'s two-hour timeouts for the Bash tool and for a request (`opencode.CLAUDE_CODE_LONG_TIMEOUT_MS`):
`scripts/overgear code build` is a whole engine build, which Claude Code would stop after two minutes. The `local` driver gets all of that from
`firemine claude` itself. The `claude` driver is also a light session like the launcher's own (`opencode.claude_code_flags`: no MCP server, no
subagents, only the project's and the local settings), so the user's user settings, hooks and plugins stay out of it.

Configuration, section `overgear` of firemine's configuration file (every key optional; the file is read by `firemine.config.load`, which
keeps the section as it is): `drivers` maps a kind to the list of drivers that are tried in turn, `local_models` a kind to the model that its `local` driver runs on,
`claude_model` (the model of the `claude` driver, which has no default) and `claude_attempts` (attempts of the `claude` driver per batch), `window` (`overgear.batch.window`) and `brain_options`
(the start options of the brain that the batch loads). With no word of the user's the brain works alone (`DEFAULT_ORDER`): `claude` sends the job's code out of this machine, so it works on a
job only when he lists it in `drivers`, or when a command names it (`only`).
"""

from __future__ import annotations

import os
import re

from firemine import opencode
from firemine.registry import Registry
from overgear import paths, trees

# The kind of a job that changes firemine itself (`trees.OWN`), whose every attempt is of this kind (`overgear.code`).
OWN_KIND = "overgear-fix"
KINDS = ("port", "patch", "fix", OWN_KIND)
DRIVERS = ("local", "claude")
# `--max-turns` of a session, by the kind of its task: a `port` has the whole change in front of it, a `patch` writes new code, an `overgear-fix` a correction with its test and its
# documents, and a `fix` has to find what is wrong in code that it did not write (at 60 the limit cut seven of the lab's first eight).
MAX_TURNS = {"port": 60, "fix": 120, "patch": 120, OWN_KIND: 120}
# Attempts one driver makes on one job before the next driver in the order takes over.
ATTEMPTS = 3
# The order of a kind that the user's configuration does not name: the brain alone, whatever model that is. Nothing that overgear does by itself sends code out of this machine.
DEFAULT_ORDER = ("local",)
DEFAULT_CLAUDE_ATTEMPTS = 2
# What the session writes last, in the job's directory beside the tree: what it changed and why.
DONE_FILE = "OVERGEAR_DONE.md"
# Characters that would make a path or an id in a permission rule something else: the list is comma-separated, a rule ends at its
# parenthesis, `*`, `?` and `[` are patterns, a newline ends a rule.
_RULE_CHARACTERS = re.compile(r"[,()*?\[\]{}\n\r]")
# What of a parent Claude Code session's CLAUDE_CODE_* variables the real Claude keeps: its sign-in and its choice of provider.
_CLAUDE_ACCOUNT_PREFIX = "CLAUDE_CODE_USE_"
_CLAUDE_ACCOUNT_NAME = "CLAUDE_CODE_OAUTH_TOKEN"
# The flag that lists the tools a session may not use.
DENIED_FLAG = "--disallowedTools="


class DriverError(ValueError):
    pass


def _section(config: dict) -> dict:
    section = config.get("overgear")
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise DriverError("the configuration's `overgear` is %r, not an object" % (section,))
    return section


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise DriverError("unknown kind %r; the kinds are %s" % (kind, ", ".join(KINDS)))


def order(kind: str, config: dict) -> list[str]:
    """The drivers that are tried, in turn, on a job of `kind`: `config["overgear"]["drivers"][kind]`, else `DEFAULT_ORDER`.

    Refuses (DriverError) a kind that is not one of `KINDS`, a `drivers` object that names another kind (a typo would silently keep the default
    order), and a list that is empty, repeats a driver (that would be more attempts than `ATTEMPTS`) or holds anything but `local` and `claude`."""
    _check_kind(kind)
    configured = _section(config).get("drivers")
    if configured is None:
        return list(DEFAULT_ORDER)
    if not isinstance(configured, dict):
        raise DriverError("config[\"overgear\"][\"drivers\"] is %r, not an object that maps a kind to a list of drivers" % (configured,))
    for named in configured:
        if named not in KINDS:
            raise DriverError("config[\"overgear\"][\"drivers\"] names the unknown kind %r; the kinds are %s" % (named, ", ".join(KINDS)))
    if kind not in configured:
        return list(DEFAULT_ORDER)
    chosen = configured[kind]
    if not isinstance(chosen, list) or not chosen:
        raise DriverError("config[\"overgear\"][\"drivers\"][%r] is %r: it must be a non-empty list of drivers (%s)"
                          % (kind, chosen, ", ".join(DRIVERS)))
    for driver in chosen:
        if driver not in DRIVERS:
            raise DriverError("config[\"overgear\"][\"drivers\"][%r] holds the unknown driver %r; the drivers are %s"
                              % (kind, driver, ", ".join(DRIVERS)))
    if len(set(chosen)) != len(chosen):
        raise DriverError("config[\"overgear\"][\"drivers\"][%r] repeats a driver: %r" % (kind, chosen))
    return list(chosen)


def claude_model(config: dict) -> str:
    """The model the `claude` driver runs on: `config["overgear"]["claude_model"]`. It has no default: who lists the driver names its model. A DriverError while the key is absent or null."""
    model = _section(config).get("claude_model")
    if model is None:
        raise DriverError("name the model that the driver claude runs on in config[\"overgear\"][\"claude_model\"], or take the driver out of config[\"overgear\"][\"drivers\"]")
    if not isinstance(model, str) or not model.strip():
        raise DriverError("config[\"overgear\"][\"claude_model\"] is %r: it must be the name of a Claude model" % (model,))
    return model


def claude_attempts(config: dict) -> int:
    """How many attempts the `claude` driver may make in one batch: `config["overgear"]["claude_attempts"]`, else `DEFAULT_CLAUDE_ATTEMPTS`."""
    attempts = _section(config).get("claude_attempts", DEFAULT_CLAUDE_ATTEMPTS)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise DriverError("config[\"overgear\"][\"claude_attempts\"] is %r: it must be a whole number of at least 1" % (attempts,))
    return attempts


def startable(config: dict, model_id: str) -> bool:
    """Whether the launcher can start the model: it is registered, the registry could read it, and its file is on the disk. The registry keeps a model whose file
    was deleted, with an `error` from the next time it looks."""
    entry = Registry(config["data_dir"]).get(model_id)
    return bool(entry and entry.get("descriptor") and not entry.get("error") and os.path.isfile(entry["path"]))


def local_models(config: dict) -> dict:
    """The models that drive a kind of job in the place of the brain: `config["overgear"]["local_models"]`, an object that maps a kind to a registered id (a copy), `{}` when the key is absent or
    null. DriverError for what is not an object, and for a kind that there is not (a typo would silently keep the brain)."""
    given = _section(config).get("local_models")
    if given is None:
        return {}
    if not isinstance(given, dict):
        raise DriverError("config[\"overgear\"][\"local_models\"] is %r, not an object that maps a kind to a model id" % (given,))
    for named in given:
        if named not in KINDS:
            raise DriverError("config[\"overgear\"][\"local_models\"] names the unknown kind %r; the kinds are %s" % (named, ", ".join(KINDS)))
    return dict(given)


def brain(config: dict, kind: str | None = None) -> str:
    """The registered id of the model that the `local` driver runs on: for a job of `kind` the one that `local_models` gives to that kind, when it is `startable`, else (a kind that is not
    in it, a model that was deleted since, no `kind`) the brain, `claude_code.model`.

    Refuses (DriverError) what `local_models` refuses, and, when it is the brain that is asked for, a `claude_code.model` that is unset or names an id that the registry
    (`config["data_dir"]`) does not hold."""
    if kind is not None:
        _check_kind(kind)
        own = local_models(config).get(kind)
        if startable(config, own):
            return own
    named = (config.get("claude_code") or {}).get("model")
    if not isinstance(named, str) or not named.strip():
        raise DriverError("no brain: set claude_code.model")
    if Registry(config["data_dir"]).get(named) is None:
        raise DriverError("no brain: set claude_code.model to a registered model id (%r is not one)" % named)
    return named


def with_brain(config: dict, model_id: str) -> dict:
    """A copy of the configuration in which `model_id` is the brain and drives every kind. `brain_options` are the start options of the model that `claude_code.model`
    names, so they stay for that one alone. The path of the configuration's file is left out: it is where `firemine.config.brain` would read the other brain."""
    section = {key: value for key, value in _section(config).items() if key != "local_models"}
    before = config.get("claude_code") or {}
    if model_id != before.get("model"):
        section.pop("brain_options", None)
    return {**{key: value for key, value in config.items() if key != "config_file"}, "claude_code": {**before, "model": model_id}, "overgear": section}


def only(driver: str | None, jobs: int) -> tuple[list[str] | None, int | None]:
    """`(drivers, claude_attempts)` for `code.new` and `batch.new` of a command that makes `jobs` jobs and is told to use one driver (`--driver`): that driver is
    each job's whole order, and `local` leaves Claude no attempt in the batch (0) while `claude` has as many attempts as there are jobs (the attempts of Claude are
    one pool for the batch, as `exams start` has them). `(None, None)` for no driver: the configuration's order and cap apply. DriverError for a driver there is not."""
    if driver is None:
        return None, None
    if driver not in DRIVERS:
        raise DriverError("unknown driver %r; the drivers are %s" % (driver, ", ".join(DRIVERS)))
    return [driver], jobs if driver == "claude" else 0


def brain_options(config: dict) -> dict | None:
    """The options the batch starts the brain with: `config["overgear"]["brain_options"]`, an object of the launcher's start options (`{"drafter": "dflash2"}`;
    a copy), or None when the key is absent or null: the brain is then loaded the way the launcher's own chat loads it. The launcher checks the options
    when it is asked to start (`bad_options`); an object without keys is an object, and starts nothing of its own. DriverError for what is not an object."""
    given = _section(config).get("brain_options")
    if given is None:
        return None
    if not isinstance(given, dict):
        raise DriverError("config[\"overgear\"][\"brain_options\"] is %r: it must be an object of the launcher's start options, for example "
                          "{\"drafter\": \"dflash2\"}" % (given,))
    return dict(given)


def _rule_text(what: str, text: str) -> str:
    if _RULE_CHARACTERS.search(text):
        raise DriverError("%s %r holds a character that would change a permission rule: one of , ( ) * ? [ ] { } or a line break" % (what, text))
    return text


def _allowed_tools(tree: str, code_id: str) -> str:
    """`--allowedTools=...` of both drivers: reading, searching (`Grep`, `Glob`) the job's directory (the tree's parent), editing the job's tree, the one
    file the session ends with in the job's directory and the job's two commands, all by absolute path. There is no bare `Read`, `Glob` or `Grep`: one
    would reach wherever it is pointed (`~/.cache/firemine`, the user's transcripts), and with no search rule at all the session could not search its
    own tree. And no `Write` rule: Claude Code applies an `Edit` rule to every tool that edits a file, and ignores (it says so on stderr) a `Write` rule."""
    if not code_id or re.search(r"\s|/", code_id):
        raise DriverError("the code job id %r is empty or holds a space or a slash" % code_id)
    tree = _rule_text("the tree", tree)
    code_id = _rule_text("the code job id", code_id)
    overgear = _rule_text("the repository", trees.REPO_ROOT) + "/scripts/overgear"
    job = os.path.dirname(tree).rstrip("/")
    done = job + "/" + DONE_FILE
    return "--allowedTools=" + ",".join(("Read(/%s/**)" % job, "Grep(/%s/**)" % job, "Glob(/%s/**)" % job, "Edit(/%s/**)" % tree, "Edit(/%s)" % done,
                                         "Bash(%s code build %s)" % (overgear, code_id), "Bash(%s code diff %s)" % (overgear, code_id)))


def _denied_tools(kept: list[str], tree: str) -> str:
    """`--disallowedTools=...` of both drivers: what the launcher's Claude Code denies already (`kept`: the subagents), reading this repository and
    the lab's `variants/`, where the answers of the exams are, by absolute path, every `git` command (the worktrees share the checkout's object
    store, so `git log --all` lists the commit of an answer's tree; the session's own diff is `code diff`), and editing the `.git` link file of its worktree
    (which would point it at another repository; `Edit` covers every tool that edits a file). Deny beats allow, and Claude Code applies a `Read` rule to
    `Grep` and `Glob` too."""
    repo = _rule_text("the repository", trees.REPO_ROOT)
    answers = _rule_text("the lab root", paths.lab_root()).rstrip("/") + "/variants"
    return DENIED_FLAG + ",".join([*kept, "Read(/%s/**)" % repo, "Read(/%s/**)" % answers, "Bash(git:*)", "Edit(/%s/.git)" % tree])


def _merge_denial(flags: list[str], denied: str) -> list[str]:
    """`flags` with `denied` in the place of their `--disallowedTools=` flag (at the end when they have none): one flag, so that no program has to
    decide what two of them mean."""
    out, placed = [], False
    for flag in flags:
        if not flag.startswith(DENIED_FLAG):
            out.append(flag)
        elif not placed:
            out.append(denied)
            placed = True
    return out if placed else [*out, denied]


def _local_environment() -> dict[str, str]:
    return {name: value for name, value in os.environ.items() if not name.startswith("ANTHROPIC_")}


def _claude_environment() -> dict[str, str]:
    env = _local_environment()
    for name in opencode.claude_session_variables(env):
        if name != _CLAUDE_ACCOUNT_NAME and not name.startswith(_CLAUDE_ACCOUNT_PREFIX):
            del env[name]
    env.update(BASH_DEFAULT_TIMEOUT_MS=opencode.CLAUDE_CODE_LONG_TIMEOUT_MS, BASH_MAX_TIMEOUT_MS=opencode.CLAUDE_CODE_LONG_TIMEOUT_MS,
               API_TIMEOUT_MS=opencode.CLAUDE_CODE_LONG_TIMEOUT_MS)
    return env


def session(driver: str, kind: str, prompt: str, tree: str, code_id: str, config: dict, model: str | None = None) -> tuple[list[str], dict, str]:
    """The headless session of `driver` on a job of `kind`: `(argv, env, cwd)`, for a runner to start. Starts nothing.

    `prompt` is what `-p` carries (the job's TASK.md), `tree` the absolute path of the job's worktree (the only place the session may edit or
    write), `code_id` the job's id (the two commands it may run), `config` the launcher's configuration (`firemine.config.load`), `model` the
    model that the driver runs on (None: `brain` of `kind` for `local`, `claude_model` for `claude`). `cwd` is the job's directory, the tree's parent. Refuses (DriverError) an unknown
    driver or kind, a tree that is not an absolute path, a `local` driver without a brain, and a `claude` driver without Claude Code or without a model. The environment is
    described in the module's docstring."""
    if driver not in DRIVERS:
        raise DriverError("unknown driver %r; the drivers are %s" % (driver, ", ".join(DRIVERS)))
    _check_kind(kind)
    if not isinstance(tree, str) or not os.path.isabs(tree):
        raise DriverError("the tree %r is not an absolute path" % (tree,))
    tree = os.path.normpath(tree)
    if tree.startswith("//"):  # normpath keeps a leading pair of slashes: the rule adds its own
        tree = "/" + tree.lstrip("/")
    if tree == "/":
        raise DriverError("the tree is the root of the file system")
    tools = _allowed_tools(tree, code_id)
    flags = opencode.claude_code_flags()
    denied = _denied_tools([flag[len(DENIED_FLAG):] for flag in flags if flag.startswith(DENIED_FLAG)], tree)
    if driver == "local":
        tail = ["--permission-mode=dontAsk", tools, denied, "-p", prompt, "--max-turns", str(MAX_TURNS[kind])]
        argv = [os.path.join(trees.REPO_ROOT, "scripts", "firemine"), "claude", "--model", model or brain(config, kind), "--no-skip-permissions", "--no-memory", "--", *tail]
        env = _local_environment()
    else:
        program = opencode.find_claude_code(config)
        if not program:
            raise DriverError("Claude Code is not installed (npm install -g @anthropic-ai/claude-code): the claude driver cannot run")
        tail = ["--permission-mode=dontAsk", tools, "-p", prompt, "--max-turns", str(MAX_TURNS[kind])]
        argv = [program, "--model", model or claude_model(config), *_merge_denial(flags, denied), *tail]
        env = _claude_environment()
    return argv, env, os.path.dirname(tree)
