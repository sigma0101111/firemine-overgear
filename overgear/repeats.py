"""A headless Claude Code session that repeats itself is stopped.

On the night of 2026-12-23 a session of the brain made the same tool call with the same input 178 times in a row, got the same answer each time, and wrote no file for an hour: only the limit of a session's time would have
ended it. What a headless session prints (`-p`) comes at its end, so it is followed in the transcript that Claude Code writes as it goes, `<configuration>/projects/<directory>/<session>.jsonl`. `named` gives the session its
id, by which the file is found whatever directory it is in, and `wait` waits for the process and reads what the transcript has got since the last look. Whoever starts a session calls the two (`overgear.code._run_session`,
`overgear.handoff.run_process`) and stops the session on every way out, `Repeats` included.

**The rule** (`Watch`): `LIMIT` calls in a row of one tool with one input are a repetition, whatever they are answered: a session that has edited nothing in between learns nothing from the fifth. What the model says between
two calls does not count, and any other call begins the count again.

**A read of a job is the exception** (`_reads_a_job`): `scripts/overgear wait`, `show` of a batch or of another work, `status` and `next` of a campaign, the tools that read a command left in the background, and `Read` of a log.
Whoever waits for a job makes that call again and again, with reason. It counts only when its answer is the one before it and came at once: an answer that changed is a job that goes on, and a call that took `WAITED_S` or
longer has waited. `JOB_LIMIT` of those in a row are a repetition too: a job that is over answers the same for ever.

A session whose transcript is not found or cannot be read is not judged: its limits of time and of turns end it, as before."""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import time
import uuid
from datetime import datetime

LIMIT = 5
JOB_LIMIT = 30
WAITED_S = 10.0
# How often the transcript is read, and how long the text of a call is at most where it is told.
POLL_S = 2.0
CALL_CHARS = 400
SESSION_FLAG = "--session-id"
_JOB_TOOLS = ("TaskOutput", "BashOutput")
_JOB_COMMAND = re.compile(r"(?:^|[\s/])overgear\s+(?:(?:\w+\s+)?(?:wait|show)\b|(?:status|next)\s+\w)")
_LOG = re.compile(r"\.(?:log|output)$")


class Repeats(Exception):
    """The session makes the same call again and again: `tool`, `call` (the tool and its input on one line, cut) and `times` in a row."""

    def __init__(self, tool: str, call: str, times: int):
        super().__init__("the same call %d times in a row: %s" % (times, call))
        self.tool, self.call, self.times = tool, call, times

    @property
    def italian(self) -> str:
        """What the session did, as the end of a sentence for the user."""
        return "ha ripetuto %d volte di fila la stessa azione (%s)" % (self.times, self.call)

    def told(self) -> str:
        """What the next session on the same work is told, for the end of its prompt."""
        return ("%s\n\nIt made this same call %d times in a row and was stopped:\n\n````\n%s\n````\n\nThe answer was no different for being asked again. Do not go the same way: make that call once at most, use what it answers, "
                "and go on to the next step of the task.\n" % (HEADING, self.times, self.call))


HEADING = "## A session before you repeated itself"


def with_told(prompt: str, found: Repeats) -> str:
    """`prompt` with what `found` tells the next session, in the place of what an earlier repetition told it."""
    return "%s\n\n%s" % (prompt.partition("\n" + HEADING)[0].rstrip("\n"), found.told())


def _reads_a_job(tool: str, given) -> bool:
    given = given if isinstance(given, dict) else {}
    return tool in _JOB_TOOLS or (tool == "Bash" and bool(_JOB_COMMAND.search(str(given.get("command"))))) or (tool == "Read" and bool(_LOG.search(str(given.get("file_path")))))


def _moment(entry: dict) -> float | None:
    try:
        return datetime.fromisoformat(entry["timestamp"]).timestamp()
    except (KeyError, TypeError, ValueError):
        return None


class Watch:
    """The calls of one session, entry by entry of its transcript (`see`)."""

    def __init__(self):
        self.last = None  # (tool, input as JSON) of the calls in a row
        self.times = 0
        self.asked: dict = {}  # the id of a read of a job that has no answer yet -> when it was made
        self.answer = None  # the last answer to such a read

    def see(self, entry: dict) -> None:
        """Take one entry; `Repeats` when it completes a repetition."""
        message = entry.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else ():
            if not isinstance(block, dict):
                continue
            if entry.get("type") == "assistant" and block.get("type") == "tool_use":
                self._called(entry, block)
            elif entry.get("type") == "user" and block.get("type") == "tool_result" and block.get("tool_use_id") in self.asked:
                self._answered(self.asked.pop(block["tool_use_id"]), _moment(entry), json.dumps(block.get("content"), sort_keys=True))

    def _called(self, entry: dict, block: dict) -> None:
        call = str(block.get("name")), json.dumps(block.get("input"), sort_keys=True, ensure_ascii=False)
        if call != self.last:
            self.last, self.times, self.asked, self.answer = call, 0, {}, None
        if _reads_a_job(call[0], block.get("input")):
            self.asked[block.get("id")] = _moment(entry)
        else:
            self._count(LIMIT)

    def _answered(self, began: float | None, ended: float | None, answer: str) -> None:
        if answer != self.answer:
            self.answer, self.times = answer, 0
        elif began is not None and ended is not None and ended - began >= WAITED_S:
            return
        self._count(JOB_LIMIT)

    def _count(self, limit: int) -> None:
        self.times += 1
        if self.times >= limit:
            tool, given = self.last
            call = "%s %s" % (tool, given)
            raise Repeats(tool, call if len(call) <= CALL_CHARS else call[:CALL_CHARS] + "...", self.times)


class _Transcript:
    """The transcript of the session `session_id` as it grows: `entries` gives what was added since it was last asked."""

    def __init__(self, session_id: str, env: dict):
        home = env.get("CLAUDE_CONFIG_DIR") or os.path.join(env.get("HOME") or os.path.expanduser("~"), ".claude")
        self.pattern = os.path.join(glob.escape(home), "projects", "*", session_id + ".jsonl")
        self.path, self.at = None, 0

    def entries(self) -> list[dict]:
        self.path = self.path or next(iter(glob.glob(self.pattern)), None)
        if self.path is None:
            return []
        try:
            with open(self.path, "rb") as stream:
                stream.seek(self.at)
                whole, end, _ = stream.read().rpartition(b"\n")  # a line that is still being written is read the next time
        except OSError:
            return []
        self.at += len(whole) + len(end)
        found = []
        for line in whole.splitlines():
            try:
                found.append(json.loads(line))
            except ValueError:
                continue
        return [entry for entry in found if isinstance(entry, dict)]


def named(argv: list[str]) -> list[str]:
    """`argv` with an id for its session when it is a headless Claude Code (`-p`) that has none: the last words of the command, which are Claude Code's own in every command that overgear makes."""
    return argv if "-p" not in argv or SESSION_FLAG in argv else [*argv, SESSION_FLAG, str(uuid.uuid4())]


def wait(proc: subprocess.Popen, argv: list[str], env: dict, timeout_s: float | None = None) -> int:
    """The exit code of the session `proc`, which was started with `argv` (`named`) and `env`. `subprocess.TimeoutExpired` after `timeout_s` (None: no limit), and `Repeats` when it repeats itself: the caller stops it. A
    process that is no such session is waited for and not watched."""
    if SESSION_FLAG not in argv:
        return proc.wait(timeout=timeout_s)
    transcript, watch = _Transcript(argv[argv.index(SESSION_FLAG) + 1], env), Watch()
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while True:
        left = POLL_S if deadline is None else min(POLL_S, max(0.0, deadline - time.monotonic()))
        try:
            return proc.wait(timeout=left)
        except subprocess.TimeoutExpired:
            for entry in transcript.entries():
                watch.see(entry)
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(argv, timeout_s) from None
