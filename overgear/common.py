"""The small helpers that every module of overgear uses, written once: the time of a record, a line of a job's log, a number out of a file, a count in a sentence, an option's value, a table.

It imports nothing of overgear. A module takes a helper by the name that it had there, `from overgear.common import now as _now`, and its tests put another in its place as before
(`mock.patch.object(module, "_now", ...)`)."""

from __future__ import annotations

import argparse
from datetime import datetime


def now() -> str:
    """The time that a record keeps: this moment, to the second, with the time zone."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def say(text: str) -> None:
    """A line of a command's answer or of a job's log, there at once for who reads the log while the job runs."""
    print(text, flush=True)


def is_int(value) -> bool:
    """A whole number of a JSON file; True and False are not numbers."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value) -> bool:
    """A number of a JSON file; True and False are not numbers."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def positive(text: str) -> int:
    """The type of an option of `argparse` that takes a whole number of 1 or more."""
    try:
        number = int(text)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of 1 or more")
    return number


def plural(count: int, noun: str) -> str:
    """`1 commit`, `3 commits`, `2 repositories`."""
    if count == 1:
        return "%d %s" % (count, noun)
    return "%d %s" % (count, noun[:-1] + "ies" if noun.endswith("y") else noun + "s")


def markdown_table(header: list, rows: list) -> list:
    """The lines of a Markdown table: `header`, then one row for each of `rows` (any cells, shown with `str`)."""
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
