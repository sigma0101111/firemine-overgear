"""One notice on the user's desktop: a long job of overgear has ended, or the PC went off by itself.

`tell` shows it with `notify-send`, which hands it to the desktop of the user's session. The user's services start with the machine, before he logs in, and go on after he has logged out: no
desktop listens then, and the program fails. What could not be shown is kept in `<state_dir>/notices.json`, and the launcher shows it, all as one notice, when a desktop listens again
(`keep_trying`, a thread of `firemine serve`). A notice stands beside a record that is written anyway, so what goes wrong here never fails who tells it.

`FIREMINE_NOTICES=off` in the environment switches the notices of a process off, and of what it starts: for the tests, which must not reach the desktop of the machine they run on, and for a program
that tells the end of its children's work itself.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from datetime import datetime

from . import config
from .jsonstore import JsonStore, StoreError

SWITCH = "FIREMINE_NOTICES"
# The longest that `notify-send` may take: a desktop that listens answers in milliseconds.
TIMEOUT_S = 5.0
# How many notices are kept (the oldest go), and how many of them are shown with their words when they are shown together.
MAX_KEPT = 20
MAX_LINES = 5
# Between two looks of the launcher at what is kept.
RETRY_S = 60


def _off() -> bool:
    return os.environ.get(SWITCH) == "off"


def _show(title: str, text: str) -> bool:
    """Whether `notify-send` showed it. Title and text are one word each of its command, after `--`: no shell reads them and a dash at their head makes no option."""
    try:
        ended = subprocess.run(["notify-send", "--app-name=firemine", "--", title, text], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return ended.returncode == 0


def _state_dir() -> str:
    """The configuration's `state_dir`, its default when the configuration cannot be read."""
    try:
        return config.load()["state_dir"]
    except Exception:
        return config.defaults()["state_dir"]


def _store(state_dir: str) -> JsonStore:
    """The notices that are kept. A file that cannot be read as such is set aside as `notices.json.bad`, or it would silence every notice after it."""
    store = JsonStore(os.path.join(state_dir, "notices.json"), 1, {"notices": []})
    try:
        store.read()
    except StoreError:
        os.replace(store.path, store.path + ".bad")
    return store


def tell(title: str, text: str, state_dir: str | None = None) -> bool:
    """Show a notice now, or keep it in `state_dir` (None: the configuration's) when it cannot be shown. True when it was shown. Nothing is raised: a notice that cannot be kept either is lost, with a
    line on stderr."""
    if _off():
        return False
    try:
        if _show(title, text):
            return True
        with _store(state_dir or _state_dir()).update() as data:
            data["notices"] = [*data["notices"], {"at": datetime.now().astimezone().isoformat(timespec="seconds"), "title": title, "text": text}][-MAX_KEPT:]
    except Exception as error:
        print("firemine: a notice is lost (%s): %s" % (text, error), file=sys.stderr)
    return False


def deliver(state_dir: str, shown: set | None = None) -> bool:
    """Show all that is kept as one notice: the newest `MAX_LINES` with their hour, the oldest of them first, and how many others there are. True when it was shown: only then it is taken out of the
    file, and one that was kept in the meantime stays. Nothing is started when nothing is kept. `shown`, when given, holds the notices already shown whose removal from the file failed: they are not
    shown again, but their removal is tried again each round, and the ones shown now are added to it before the file is written."""
    if _off():
        return False
    store = _store(state_dir)
    kept = store.read()["notices"]
    if not kept:
        return False
    pending = kept if shown is None else [each for each in kept if (each["at"], each["title"], each["text"]) not in shown]
    if pending:
        lines = ["%s %s" % (each["at"][11:16], each["text"]) for each in pending[-MAX_LINES:]]
        if len(pending) > MAX_LINES:
            lines.append("e altri %d" % (len(pending) - MAX_LINES))
        if not _show("firemine: mentre non c'eri", "\n".join(lines)):
            return False
        if shown is not None:
            shown.update((each["at"], each["title"], each["text"]) for each in pending)
    with store.update() as data:
        if shown is None:
            data["notices"] = [each for each in data["notices"] if each not in kept]
        else:
            data["notices"] = [each for each in data["notices"] if (each["at"], each["title"], each["text"]) not in shown]
    return True


def keep_trying(state_dir: str, stop: threading.Event) -> None:
    """Deliver what is kept, now or later, until `stop` is set. An error of one round prints one line and the next round goes on; a notice that was shown but could not be taken out of the file is
    remembered, so it is not shown again every minute."""
    shown: set = set()
    while not stop.is_set():
        try:
            deliver(state_dir, shown)
        except Exception as error:
            print("firemine: a kept notice could not be delivered: %s" % error, file=sys.stderr)
        stop.wait(RETRY_S)
