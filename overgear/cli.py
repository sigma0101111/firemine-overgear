"""Command line of overgear: one subcommand per module listed in MODULES."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import traceback
from collections.abc import Callable

from overgear import confine, powerlog

# Later tasks append their module names here; each module defines register(subparsers).
MODULES: list[str] = ["campaign", "series", "jobs", "phases", "handoff", "exact", "probe", "knobs", "profile", "screen", "numerics", "ncnumerics", "duel", "code", "batch", "exams", "scout", "strangers", "families", "brainload", "find", "board", "quality", "enginecheck", "drafters", "adopt", "bump", "cookbook", "prscout", "flags", "machine", "explore", "same", "experts", "findings", "improve", "kernel", "clues", "brain", "pause", "leftovers", "hours", "upgrade", "memfit", "steps", "review", "night", "archs", "outdated", "mend"]

# The environment variable of a program that a page of the launcher started for its user, a press: the path of the file that takes its output. The page shows him the last line of that file when the program fails.
PRESS_LOG = "FIREMINE_PRESS_LOG"

# Subcommand name -> its function. Valid only after build_parser() has run (it is cleared and
# refilled on every call): do not read it at import time.
COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {}


def add_command(
    subparsers: argparse._SubParsersAction,
    name: str,
    help_text: str,
    func: Callable[[argparse.Namespace], int],
) -> argparse.ArgumentParser:
    """Register one subcommand; func receives the parsed namespace and returns the exit code."""
    parser = subparsers.add_parser(name, help=help_text, description=help_text)
    parser.set_defaults(run=func)
    COMMANDS[name] = func
    return parser


def guarded(
    command: Callable[[argparse.Namespace], int], errors: tuple[type[BaseException], ...]
) -> Callable[[argparse.Namespace], int]:
    """Wrap a command: an exception of one of `errors` is one line on stderr and exit code 1, not a traceback; in a press one more line follows, for its user (`_failed`)."""

    def run(args: argparse.Namespace) -> int:
        try:
            return command(args)
        except errors as error:
            return _failed(error, f"overgear: {error}", getattr(args, "press_log", None))

    return run


def _failed(error: Exception, says: str, press_log: str | None) -> int:
    """Print `says`, what went wrong, on stderr, and return the exit code 1. In a press (`press_log`, the file that has it all) the last line is in Italian: the error's own `italian`, an attribute of its class or of
    the one that was raised, else where the details are. An error whose message is Italian is its own `italian`, and is said once."""
    if press_log:
        sys.stdout.flush()  # it goes to the same file, and what the command printed comes before
    print(says, file=sys.stderr)
    italian = getattr(error, "italian", None) or f"C'è stato un errore del programma: i dettagli sono in {press_log}."
    if press_log and italian != str(error):
        print(italian, file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="overgear",
        description="Deterministic per-model speed campaigns on the local GPU.",
    )
    parser.add_argument(powerlog.FLAG, action="store_true", dest="after_power_off",
                        help="let one start of a step go that the machine went off with (before the command; the hold that begins writes the word down, `overgear.powerlog`)")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    COMMANDS.clear()
    for module_name in MODULES:
        importlib.import_module(f"overgear.{module_name}").register(subparsers)
    return parser


def main(argv: list | None = None) -> int:
    """Run the command named in argv and return its exit code; with no command print help and return 2."""
    press_log = os.environ.pop(PRESS_LOG, None)  # first of all: no job and no child of a press is one
    confine.whole_processor()  # what this command starts, an engine or a job, must not keep to the processors of the terminal that it was typed in
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
        if not hasattr(args, "run"):
            parser.print_help()
            return 2
        args.press_log = press_log
        if args.after_power_off:
            os.environ[powerlog.ENV_FLAG] = "1"  # a job that this command starts has it too: its first hold writes the word down and the rest are holds like any
        return args.run(args)
    except powerlog.PowerOffError as error:  # a hold was refused: no command lists it among its own errors, and its sentence is what the person reads
        return _failed(error, f"overgear: {error}", press_log)
    except Exception as error:
        if not press_log:
            raise
        return _failed(error, traceback.format_exc().rstrip("\n"), press_log)
