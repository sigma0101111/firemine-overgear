"""Mode 2 hand-off: Claude plans and reviews, the local model executes a step through Claude Code.

- `brief <slug> [--task TEXT]` prints a self-contained brief for the executor. A Claude Code that `firemine claude` starts reads
  only the project's settings, so the brief carries everything: where the dossier is, which phase the campaign is in and the
  next command, Claude's task, the absolute paths of the documents, and how to work (GPU commands as jobs, the journal, stop).
  There is none for a campaign that the user stopped (`Campaign.stopped`), and so no `exec`.
- `note <slug> TEXT` appends a `driver` entry to DIARIO.md: how the executor (or the driver) writes what it did and found.
- `exec <slug> [--model ID] [--task TEXT] [--max-turns N]` runs that brief headless,
  `scripts/firemine claude --model ID --no-skip-permissions -- --permission-mode=dontAsk --allowedTools=Bash(scripts/overgear:*),Read -p <brief> --max-turns N`, from the repository root (the script path is relative), with its output in `<campaign>/exec/<time>.log`, and returns the
  exit code of Claude Code. It blocks until Claude Code ends, so Claude starts it in the background (`run_in_background`).
  DIARIO.md gets an `exec` entry when it starts, with the driver model, and one when it ends. Headless, nobody answers a permission question: the
  executor may run `scripts/overgear` (whose `run` starts only overgear's own commands) and read files, and any other tool call is
  refused. Of overgear's own commands it may not run the ones that only Claude gives (`campaign.refuse_under_executor`: `new`, `decide`, `skip`, `reopen`, `drop-series`,
  `adopt`, `bump`, `fetch`, `mend`, `memfit`, `steps`, `arch new`, `arch run`, `arch land`, `upgrade`, `clean`, `pause`, `resume`, `brain set`, `clues close`, `clues land`, `clues undo`, `cookbook learn`, `review`, `night`, `ncnumerics --again`): `run_process` puts `OVERGEAR_EXECUTOR` in the environment of the run, every command and job of the
  executor inherits it, and those commands refuse when they see it; the brief says so as well, but it is not the brief that stops them. That holds because of
  `--permission-mode=dontAsk` (a tool that is not pre-approved is refused instead of decided: Claude Code's default mode here is `auto`, whose classifier let a probe's
  `ls /tmp` run on 2026-12-06) and of `--no-skip-permissions`:
  `--allowedTools` only pre-approves tools and denies nothing, so with
  `claude_code.skip_permissions` set (the user's configuration) `firemine claude` would add `--dangerously-skip-permissions` and the
  executor could run any command and edit any file. The flag keeps that one flag out of the executor's run; the user's settings are not
  touched and the setting still applies to every other Claude Code the launcher starts.
  `ID` is the registered id of the model that drives the step (`driver_model`): the one given, else the one the launcher has ready;
  with neither, or when it is the campaign's own model, `exec` refuses. `firemine claude` without `--model` would take the first
  registered model, which after a series is an arbitrary one.

A GPU command refuses the model that drives it (`refuse_own_driver`): `firemine claude` puts `ANTHROPIC_MODEL=<registered id>` in the
environment of Claude Code, and so of every command it runs and every detached job it submits. That id is the driver's, in mode 1 (the
local model runs `firemine claude` itself) as in mode 2 (`exec`); the series' reservation would stop its engine.

The executor's own GPU work goes through `scripts/overgear run` and `wait` (jobs.py), which hold the GPU lock and the launcher's
reservation: `exec` itself takes neither, and it does not call a model.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import IO

from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import cli, launcher, paths, repeats
from overgear.campaign import ENV_EXECUTOR, PHASES, Campaign, CampaignError

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO_ROOT, "overgear", "docs")
# Relative to the repository root, where `exec` runs it: it is the wrapper `firemine claude` is started with.
FIREMINE = "scripts/firemine"
DEFAULT_MAX_TURNS = 40
# What the headless executor may do without a permission question: overgear's commands and reading files. `=` keeps the list
# from swallowing the next argument (docs/agent-guide.md, Claude Code's flags). The list only pre-approves: what makes every other
# tool call refused is that the run does not bypass permissions, so `exec` always passes NO_SKIP_PERMISSIONS to `firemine claude`,
# which otherwise adds --dangerously-skip-permissions when `claude_code.skip_permissions` is set.
EXECUTOR_TOOLS = "--allowedTools=Bash(scripts/overgear:*),Read"
# The mode that refuses what the list does not pre-approve. Without it Claude Code runs in its default mode, `auto` on this machine, whose
# classifier approves commands it judges safe: the 2026-12-06 probe's `ls /tmp` ran.
EXECUTOR_MODE = "--permission-mode=dontAsk"
NO_SKIP_PERMISSIONS = "--no-skip-permissions"
# How long an executor that is stopped has to end before it is killed.
STOP_GRACE_S = 15.0


class HandoffError(ValueError):
    pass


ERRORS = (HandoffError, CampaignError, firemine_config.ConfigError)

NO_DRIVER = "no model is ready at the launcher: pass --model <id> (the local model that drives the step)"

OWN_DRIVER = ("the model that drives you (%s) is this campaign's own model: the GPU reservation would stop it. Drive this campaign from "
              "another model (scripts/overgear exec <slug> --model <id>) or from Claude")

OWN_DRIVER_FILES = ("the model that drives you (%s) is one of the model files of this command: the GPU hold would stop it. Run the command from "
                    "another model or from Claude")

OTHER_DRIVER = ("the model that drives you (%s) is another registered model than this campaign's (%s), and `%s` serves the campaign's model at the launcher with no reservation "
                "(the launcher would refuse the request that loads it): every request that your own session makes asks the launcher for %s, which stops the engine under the job and loads "
                "it, and the job's next request loads the campaign's model again, a full load each time, while each of them waits behind the other. Run it from the campaign's own model "
                "or from Claude")

BRIEF = """\
You are the executor of an overgear campaign: a per-model speed campaign on the local GPU. This brief is all you are told.
Do the task below, write down what you did and found, and stop.

THE CAMPAIGN
  name:        {slug}
  model:       {model}
  quantization {quant}, context {context}: every arm keeps both
  dossier:     {dossier}
               stato.json is the machine state, PIANO.md the plan, DIARIO.md the journal. Read PIANO.md and the end of DIARIO.md first.
  repository:  {repository}
               Run every command from this folder: the commands below are written relative to it.

WHERE IT IS
  phase: {phase}
  next command: {next_step}

THE TASK
{task}

READ THESE FIRST (absolute paths)
  {procedure}
      the steps of phase {phase_name}
  {rules}
      the measurement rules
  {pitfalls}
      the mistakes made before and the guard against each

HOW TO WORK
  1. GPU commands. Never start an engine or a benchmark yourself. Start the overgear command as a detached job:
         scripts/overgear run {slug} -- <command...>
     then follow it with
         scripts/overgear wait {slug} <job>
     `wait` prints the job's log and returns the job's exit code. Exit code 124 means the job still runs: call `wait` again.
     Exit code 143 means that somebody stopped the job: run `scripts/overgear next {slug}`, and when it says `stopped by the user`, start nothing and stop.
     `baseline`, `profile`, `screen`, `confirm` and `numerics` start their own job and print its id: do not wrap them in `run`; wait
     for that job the same way. Kill nothing by name.
     Run `wait` in the foreground (not in the background): this session is headless and nothing wakes you when a background
     command ends. Your commands may wait up to two hours.
     You may run `scripts/overgear` commands and read files, nothing else: no other command, no edit.
  2. The journal. Write what you did and what you found, with the numbers, the job ids and the files, by
         scripts/overgear note {slug} "<text>"
     Write it as you go, not only at the end: the next session starts from DIARIO.md.
  3. Stop after the task. Do not start the next phase. `new`, `decide`, `skip`, `reopen`, `drop-series`, `adopt`, `bump`, `fetch`, `mend`, `memfit`, `steps`, `arch new`, `arch run`, `arch land`, `upgrade`, `clean`, `pause`, `resume`, `brain set`,
     `clues close`, `clues land`, `clues undo`, `cookbook learn`, `review`, `night` and `ncnumerics --again` are Claude's calls and are refused to you (OVERGEAR_EXECUTOR is set in your environment, and in every job you
     start): do not run them. When the task is done, or a command fails in a way the documents do not explain, write a note and stop.
     A step of the procedure marked "(Claude)" (writing an arm file, building a tool, deleting a file, running a duel, `refusals`, `drafters-vocab` and `adopt`) is not yours, and
     neither is a command line with `<...>` in it that the task does not fill in: write a note that names the step and stop.
"""


def current_phase(campaign: Campaign) -> tuple[str, str] | None:
    """(name, status) of the first phase that is neither done nor skipped, or None when every phase is closed."""
    for name in PHASES:
        status = campaign.state["phases"][name]["status"]
        if status not in ("done", "skipped"):
            return name, status
    return None


def brief(campaign: Campaign, task: str | None = None) -> str:
    """The executor's brief for the campaign as it is now. It does not change the dossier. HandoffError for a campaign that the user stopped (`Campaign.stopped`): there is no next command to run, and the
    executor's own model would take the card that he has just asked for."""
    stopped = campaign.stopped()
    if stopped:
        raise HandoffError(stopped)
    invariants = campaign.state["invariants"]
    phase = current_phase(campaign)
    task = (task or "").strip()
    return BRIEF.format(
        slug=campaign.state["slug"],
        model=invariants["model"],
        quant=invariants["quant"],
        context=invariants["context"],
        dossier=os.path.abspath(campaign.dir),
        repository=REPO_ROOT,
        phase="none (every phase is done or skipped)" if phase is None else "%s (%s)" % phase,
        phase_name="none: there is nothing left" if phase is None else phase[0],
        next_step=campaign.next_step(),
        task=task or "(no task text: run the next command above (a line with <...> in it is a template: if the task does not name the files, "
                     "write a note and stop), follow the documents for what comes after it, and stop)",
        procedure=os.path.join(DOCS, "PROCEDURE.md" if phase is None else "procedure/%02d-%s.md" % (PHASES.index(phase[0]) + 1, phase[0])),
        rules=os.path.join(DOCS, "RULES.md"),
        pitfalls=os.path.join(DOCS, "PITFALLS.md"),
    )


def note(campaign: Campaign, text: str) -> None:
    """Append `text` to DIARIO.md as a `driver` entry."""
    if not text.strip():
        raise HandoffError("note is empty")
    campaign.journal("driver", text)


def _own_ids(paths: list[str], config: dict) -> set[str]:
    """The registered ids of the models whose file is one of `paths`: the registry entries whose file is that one (by the file, as `phases` finds it,
    not by the name or the way the path was typed)."""
    wanted = {os.path.realpath(path) for path in paths}
    return {entry["id"] for entry in Registry(config["data_dir"]).list() if os.path.realpath(entry["path"]) in wanted}


def _campaign_files(campaign: Campaign) -> list[str]:
    return [campaign.state["invariants"]["model"]]


def driver_model(campaign: Campaign, config: dict, model: str | None) -> str:
    """The registered id of the model that drives the executor: `model` if it is given, else the one the launcher has ready.

    Refuses (HandoffError) with no model given and none ready (or no launcher), and a model that is the campaign's own: the
    series' reservation stops the launcher's engine, so the measured model cannot be the one that drives its campaign.
    `config` is the launcher's configuration (`firemine.config.load`)."""
    if model is not None and not model.strip():
        raise HandoffError("--model is empty: pass the registered id of the local model that drives the step")
    chosen, source = model, "--model"
    if chosen is None:
        chosen, source = launcher.ready_model(launcher.launcher_url(config), config.get("api_key")), "the model ready at the launcher"
        if chosen is None:
            raise HandoffError(NO_DRIVER)
    if chosen in _own_ids(_campaign_files(campaign), config):
        raise HandoffError("%s, %s, is the model of this campaign (%s): the measured model cannot drive its own campaign, because the "
                           "reservation would stop it. Pass --model <id> of another local model."
                           % (source, chosen, campaign.state["invariants"]["model"]))
    return chosen


def refuse_own_driver_files(paths: list[str], config: dict, env: Mapping[str, str], message: str = OWN_DRIVER_FILES) -> None:
    """Refuse (HandoffError, `message % driver`) when the model that drives this process is one of the model files `paths`.

    The driver is the `ANTHROPIC_MODEL` of `env` (production callers pass `os.environ`): `firemine claude` sets it to the registered id of
    the model it starts Claude Code on, and every command and detached job of that session inherits it. The launcher's ready model is not
    asked: it says what is loaded, not who drives, and a launcher that is down has no engine to stop. A driver that is not the registered id of
    one of `paths` (another local model, a Claude model) and no driver at all go through. `config` is the launcher's configuration
    (`firemine.config.load`). A command that works on files without a campaign (`duel`) calls this with its files."""
    driver = env.get("ANTHROPIC_MODEL")
    if driver and driver in _own_ids(paths, config):
        raise HandoffError(message % driver)


def refuse_other_driver(campaign: Campaign, config: dict, env: Mapping[str, str], command: str) -> None:
    """Refuse (HandoffError, `OTHER_DRIVER`) when the model that drives this process is another registered model than the campaign's, for a job that makes the launcher serve the
    campaign's model itself and holds the GPU lock but no reservation (the refusal count, the draft vocabulary: `command` names it): the driver's own requests, which every turn of
    its session sends to the launcher, would switch the engine under the job. The campaign's own model as driver is no refusal (the engine is the one that it wants), nor is a driver
    that is not a registered id (a Claude model) and no driver at all. The driver is `ANTHROPIC_MODEL` of `env`, as for `refuse_own_driver_files`."""
    driver = env.get("ANTHROPIC_MODEL")
    if driver and driver in {entry["id"] for entry in Registry(config["data_dir"]).list()} and driver not in _own_ids(_campaign_files(campaign), config):
        raise HandoffError(OTHER_DRIVER % (driver, campaign.state["invariants"]["model"], command, driver))


def refuse_own_driver(campaign: Campaign, config: dict, env: Mapping[str, str]) -> None:
    """Refuse (HandoffError, `OWN_DRIVER`) when the model that drives this process is the campaign's own: `refuse_own_driver_files` of the campaign's
    model, with the campaign's sentence (the series' reservation would stop its engine)."""
    refuse_own_driver_files(_campaign_files(campaign), config, env, OWN_DRIVER)


def run_process(argv: list[str], stdout: IO[str], cwd: str) -> int:
    """Run `argv` in `cwd` with its output (standard error too) in `stdout` and no input; return its exit code. The run is the executor's: its environment has
    `campaign.ENV_EXECUTOR`, which the commands that only Claude gives look for (`campaign.refuse_under_executor`). `repeats.Repeats` when the session makes the same call again and
    again; then, and on an interrupt, it is stopped (the jobs that it started are detached, and go on)."""
    argv, env = repeats.named(argv), {**os.environ, ENV_EXECUTOR: "1"}
    process = subprocess.Popen(argv, stdout=stdout, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd, env=env)  # in this process's group: what stops `exec` stops it too
    try:
        return repeats.wait(process, argv, env)
    except BaseException:
        process.terminate()
        try:
            process.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise


def execute(
    campaign: Campaign,
    config: dict,
    model: str | None,
    task: str | None,
    max_turns: int,
    runner: Callable[[list[str], IO[str], str], int] | None = None,
    now: Callable[[], datetime] | None = None,
    say: Callable[[str], None] | None = None,
) -> int:
    """Run the brief through `firemine claude --model ID --no-skip-permissions -p` for at most `max_turns` turns; return Claude Code's exit code.

    `config` is the launcher's configuration and `model` the driver the caller asked for (None: the one ready at the launcher):
    `driver_model` names the ID or refuses, before anything is written. `runner(argv, stdout, cwd)` runs the command (run_process);
    `now` gives the time that names the log; `say` is told the driver and the log's path before the run starts. A log that exists
    is never overwritten. HandoffError for a session that repeats itself (`overgear.repeats`), after the journal has said so."""
    if max_turns < 1:
        raise HandoffError("--max-turns must be at least 1, got %d" % max_turns)
    driver = driver_model(campaign, config, model)
    argv = [FIREMINE, "claude", "--model", driver, NO_SKIP_PERMISSIONS, "--", EXECUTOR_MODE, EXECUTOR_TOOLS, "-p", brief(campaign, task),
            "--max-turns", str(max_turns)]
    directory = os.path.join(campaign.dir, "exec")
    os.makedirs(directory, exist_ok=True)
    log = os.path.join(directory, (now or datetime.now)().strftime("%Y%m%d-%H%M%S") + ".log")
    try:
        stdout = open(log, "x", encoding="utf-8")
    except FileExistsError:
        raise HandoffError("%s exists: two `exec` started in the same second" % log) from None
    with stdout:
        campaign.journal("exec", "started: driver %s, at most %d turns, log %s" % (driver, max_turns, log))
        if say:
            say("exec %s: driver %s" % (campaign.state["slug"], driver))
            say("exec %s: log %s" % (campaign.state["slug"], log))
        code, ended = None, "ended without an exit code (interrupted or not started)"
        try:
            code = (runner or run_process)(argv, stdout, REPO_ROOT)
            ended = "ended with exit code %d" % code
        except repeats.Repeats as error:
            ended = "La sessione di %s %s ed è stata fermata." % (driver, error.italian)
            raise HandoffError("the session of %s repeats itself and was stopped, %s; give the step to another model or do it yourself" % (driver, error)) from None
        finally:
            campaign.journal("exec", ended)
    return code


# ------------------------------------------------------------------ commands

def _cmd_brief(args) -> int:
    print(brief(Campaign.open(paths.campaign_root(), args.slug), args.task))
    return 0


def _cmd_note(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    note(campaign, " ".join(args.text))
    print("noted")
    print("next: %s" % campaign.next_step())
    return 0


def _cmd_exec(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    code = execute(campaign, firemine_config.load(), args.model, args.task, args.max_turns, say=lambda line: print(line, flush=True))
    print("exec %s: ended with exit code %d" % (args.slug, code))
    print("next: %s" % Campaign.open(paths.campaign_root(), args.slug).next_step())
    return code


def register(subparsers) -> None:
    brief_ = cli.add_command(
        subparsers, "brief", "print the self-contained brief of the executor (mode 2)", cli.guarded(_cmd_brief, ERRORS)
    )
    brief_.add_argument("slug")
    brief_.add_argument("--task", help="what Claude wants done, as free text")

    note_ = cli.add_command(
        subparsers, "note", "append a driver entry to DIARIO.md", cli.guarded(_cmd_note, ERRORS)
    )
    note_.add_argument("slug")
    note_.add_argument("text", nargs="+", help="what was done or found")

    exec_ = cli.add_command(
        subparsers,
        "exec",
        "run the brief headless on the local model (firemine claude -p) and return its exit code",
        cli.guarded(_cmd_exec, ERRORS),
    )
    exec_.add_argument("slug")
    exec_.add_argument("--model", help="registered id of the local model that drives the step (default: the one ready at the launcher)")
    exec_.add_argument("--task", help="what Claude wants done, as free text")
    exec_.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS, help="the turn budget of Claude Code (default %(default)d)")
