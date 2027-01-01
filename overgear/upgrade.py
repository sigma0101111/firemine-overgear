"""`upgrade`: a model from the words that the user types to its adoption, with nobody to drive it.

An upgrade is one detached job that can die at any moment, and one is made at a time (`Runner._take_the_turn`). Its dossier is `<lab>/upgrades/u<N>/`, and its record, `UPGRADE.json`, is written whole by one process,
the runner that holds its `RUN.lock`, after each thing that it does. The record is all that the next run needs: a step that is done is not made again, and what a step makes (a find, a download, a duel, a bump, a
campaign) is found where it is. The steps, in order:

- `limits`: the launcher answers; what overgear wrote of its last campaigns and nobody committed is committed (`remedies.keep_the_record`), because `bump adopt` and `adopt` would refuse beside it, hours later. It is the one
  step that every run makes again.
- `find`: the model that he named, by words (`choose.meant`), by the id of a repository or the address of its page (`asked.repo`), its repositories and those of its original; what will be downloaded at most and what
  stays free, said before anything is. The command `upgrade` makes these two itself, so that he reads them at once, and leaves the rest to its job.
- `reference`: the file of the original that the others are scored against; its header says the trained context, the architecture, and whether the model is dense and has a head that drafts. With no original the header of a
  file of the model says it, read on the site: what is downloaded is what the step `files` chooses.
- `bump`: an engine that suits the model and is not there is built (`remedies.build_the_missing`). For an architecture that no engine's build reads, the second llama.cpp, which has no patch to carry, moves to the oldest
  release that reads it. A release that failed is not tried again (`overgear.upgradeengines`): the upgrade waits, whatever step it
  had come to, until an engine reads the model or there is a release that is younger by a week.
- `drafter`: the drafter file (DFlash2 or DSpark) of a model that has no head for it. It comes before the files, because it takes room on the card from the context.
- `memory`: what the model holds of the card, by real starts, when its architecture never started here (`overgear.upgrademeasure`).
- `files`: the context and the files to compare (`choose.candidates`), asked of the launcher's own count (`App.decide`) first by their size and then by their own headers.
- `tool`, `duel`: the program that scores them, built when it is missing, and the duel, which puts the files in the order to install them (`choose.file_of`).
- `campaign`: the command `new` for the first of them.
- the ten phases of that campaign, `intake` to `adopt` (`Runner._phases`), each a step with its own name, and between `baseline` and `profile` the step `improve`, the loop
  that looks for more speed (`overgear.upgrademeasure`), on an engine that it can work on: `Campaign.next_step()` says where the campaign goes on, and `overgear.settle` makes one command of it. A decision goes
  to PIANO.md too. When a file refuses too much its campaign is left with a note, and the next of `files` gets one of its own. After the adoption the model is tried
  once (`works`), and that is the end, whatever it finds.

Everything is done by `Hands`: a command of overgear in a process of its own, with its arguments as a list, so that what he typed is one word of it and no shell reads it. What a command prints goes to the journal,
`DIARIO.md`: the terminal and the log of the job have this program's own sentences, which are the ones that he reads.

**What stops it.** A question (`Ask`) is about something that only the user can say, one of `QUESTIONS`, with the answers ready; the last one always leaves everything as it is. He presses one on a page, which
gives it with `answer`. What a programmer would be asked is decided by a rule, which the record keeps in `rules`, with the number of the gap of the spec when a better rule needs something that is
not built: an open clue is passed and named; a model with no original, or whose original nothing here can score, takes the largest file that fits; a bump that is not good for the models that he uses is not adopted. What the
rules of a phase do not settle (`choose.Unsettled`) has a rule of its own in `overgear.remedies`. When the way on is outside this program (a release that does not exist yet, room on the disk) the upgrade `Waits`, and its next
run tries again. A step that another measurement is in the way of looks again `BUSY_TRIES` times, every `BUSY_S`, and then the upgrade waits for that too; one that fails is made once more after `RETRY_S`, and then it is a
question. Whatever happens, the models that were installed still are: nothing here touches them. A model that this upgrade put in the list of the launcher and did not install leaves it at the end (`Runner._out_of_the_list`).

**What leaves the disk** is what the answer that he pressed names, and nothing else: files that an upgrade brought (`brought`) and builds of the lab, as long as nobody uses them. `overgear.leftovers` says which these are,
and alone deletes. What this upgrade has chosen is in `uses` from before its first question, so that no list has it. When an upgrade ends (`Runner._close`) he is asked once whether what is left over may go (`discard`).
The GB that an answer names are those that the disk is sure to get back (`leftovers.frees`), and no run looks before the disk shows them (`Runner._given_back`).

**What goes on by itself** (`overgear.again`, which a timer starts): an upgrade whose runner is gone because the PC restarted or the runner was killed, and one that waits, at the pace of `PACE`. Beside a wait stands the
question `waits`: he can have it tried at once, or leave the model. While a clock limit against the power-offs is missing (`missing_limits`) nothing that takes the card begins: the upgrade waits for a restart.

**The pause** (`pause`, `resume`) gives the card back in the middle of anything: a file in the dossier, which a thread of the runner looks for while it works (`_Watch`), or which `pause` acts on itself when nobody runs the
upgrade. What works then is stopped by its kind (`Runner._paused`), and an installation is finished first. He reads who else needs the card (`_who_has_the_card`), and the next run goes on from the record; or he leaves the
model, which is the other answer of the question `paused`.

When the model is adopted, `Runner._finish` makes it the brain of overgear if that was asked for, and writes what was `installed`. The user's report (`overgear.upgradereport`) is written with the record, each time
(`Upgrade.write`). However an upgrade ends (`Runner._close`), each of its campaigns gets its `ORE.md`, where the hours of the card went (`overgear.hours`).
"""

from __future__ import annotations

import collections
import contextlib
import fcntl
import functools
import itertools
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import threading
import time
import traceback
import urllib.parse
from collections.abc import Callable, Iterator
from typing import NoReturn

from firemine import classify, cli as firemine_cli, config as firemine_config, dflash2, gguf, limits, matrix, notice
from overgear import (adopt, arms, batch, bumpfile, bumpfinal, bumpjudge, campaign, choose, cli, clues, duel, exams, find, fsio, gate, hf, hours, jobs, launcher, leftovers, numerics, paths, phases, powerlog,
                      quantword, remedies, scout, settle, trees, upgradearch, upgradeengines, upgradelarge, upgrademeasure, upgradenames, upgradereport)
from overgear.common import now as _now, say as _say
from overgear.pause import PauseError, adopts, forget, only_one as one_press

UPGRADES_DIR = "upgrades"
UPGRADE_FILE, JOURNAL_FILE, RUN_LOCK, PAUSE_FILE = "UPGRADE.json", "DIARIO.md", "RUN.lock", "PAUSE"
# `running`: a runner has it, or is to go on with it; `asks`: it waits for his answer (`ask`); `paused`: he stopped it; `waits`: it waits for what `waits_for` says, and each run tries again. It has ended in the three
# others (`leftovers.ENDED`): `stopped`: he left it; `failed`: it could not be done; `done`: the model is installed. The model of before stays in the first two.
STATES = ("running", "asks", "paused", "waits", "stopped", "failed", "done")
UNDER_WAY = ("running", "asks", "paused")  # beside one of these no other upgrade that waits is tried (`under_way`)
# The steps in their order, each with what he reads while it is made: those that lead to a campaign, its phases, and the one that comes after the adoption when it was asked for.
SEARCH = "improve"  # the step between two phases of the campaign: the loop that looks for more speed, once the baseline is decided
DOING = {"limits": "Controllo che sia tutto pronto", "find": "Cerco il modello", "reference": "Scarico l'originale", "bump": "Controllo che un motore sappia farlo funzionare",
         "drafter": "Cerco il file che lo fa scrivere più in fretta", "memory": "Misuro quanta memoria serve", "files": "Scelgo i file e li scarico", "tool": "Preparo il confronto dei file", "duel": "Confronto i file con l'originale",
         "campaign": "Preparo le misure",
         "intake": "Leggo il file", "quality": "Conto i rifiuti", "engines": "Scelgo il motore", "drafters": "Preparo le bozze", "baseline": "Misuro la velocità di partenza",
         SEARCH: "Cerco come farlo andare più veloce",
         "profile": "Cerco dove va il tempo", "screen": "Provo le impostazioni", "confirm": "Confermo le più veloci", "numerics": "Controllo che le risposte non cambino", "adopt": "Installo",
         "brain": "Provo il modello come motore di overgear"}
STEPS = tuple(name for name in DOING if name not in (*campaign.PHASES, SEARCH, "works", "brain"))
FOREGROUND = "find"  # the last step that the command `upgrade` makes itself
# The questions that are his, each with what it is about in the notice. Three are told by none: `paused` is that of an upgrade that he stopped himself, `discard` stands beside the end of one and stops nothing, and `waits`
# stands beside a wait, which is told itself.
QUESTIONS = {"name": "quale modello vuoi", "context": "quanto contesto usare", "disk": "spazio sul disco", "drafter": "due file che fanno la stessa cosa", "abliterated": "un modello che rifiuta",
             "large": "un modello lento", "maker-code": "eseguire il programma di chi ha fatto il modello", "power": "il PC si è spento", "failed": "un passo non riesce", "paused": None, "discard": None, "waits": None}
STATE_OF = {"paused": "paused", "discard": None, "waits": "waits"}  # the state that a question puts its upgrade in, `asks` when it is not here; None: it leaves the state as it is
LAST, KEEP = "Lascia stare, resta il modello di prima", "Tieni tutto"  # the last answer of a question, and that of `discard`
LEAVE = "Lascia stare, il modello resta installato"  # that of a pause which came when the model was installed by then
NOW = "Riprova adesso"  # the first answer of `waits`
WAIT_FOR_IT, WAIT_FOR_A_VERSION = "Aspettalo: ci riprovo ogni giorno", "Aspetta una versione senza rifiuti: ci riprovo ogni giorno"  # an answer of `name`, and one of `abliterated`, that make the upgrade wait
# What an upgrade can wait for (`Waits`), each with how often `overgear.again` tries it, as he reads it. What somebody has to publish is asked for once a day; what he can change himself, or passes by itself, each time.
# A word that is not here is tried each time.
DAILY, ALWAYS = "Ci riprovo da solo una volta al giorno.", "Ci riprovo da solo a ogni avvio del PC e ogni notte."
PACE = {"engine": DAILY, "bump": DAILY, "name": DAILY, "context": DAILY,
        "site": ALWAYS, "launcher": ALWAYS, "disk": ALWAYS, "drafter": ALWAYS, "limits": ALWAYS, "busy": ALWAYS,
        "card": "Ci riprovo da solo quando riavvii il PC."}
DELETES = "Cancella "  # what an answer that deletes begins with, and no other
MAX_NAMES = 5
MAX_DRAFTERS = 2  # how many files of one kind he can choose between
MAX_NOTICES = 20  # how many of the last ones the record keeps
MONTHS = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre")
# Why a press does nothing.
CHANGED = "la domanda è cambiata: guarda quella nuova"
IN_USE = "quei file ora servono: riprova quando overgear ha finito"
GONE = "Quei file non c'erano già più."  # the end of a `discard` all of whose files somebody has deleted since
ENOUGH = "Lo spazio ora c'è: non ho cancellato niente."  # what comes of a yes to make room when the room is there already
ONE_AT_A_TIME = "un modello alla volta: aspetta che finisca, oppure premi Ferma e poi Lascia stare"
# What an upgrade is asked: `asked` of its record. The answers change it, and a runner takes `after_power_off` away when it has used it.
ASKED = {"words": None,  # the model, as he typed it
         "quant": None, "context": None,  # his own, which nothing changes but an answer of his; None: the rules choose
         "brain": False,  # the model becomes the brain of overgear once it is installed
         "path": None,  # the file that he named in place of a model: it is the one candidate
         "campaign": None,  # the campaign to take up where it is, in place of a model
         "repo": None,  # the version of it that he named, a repository without refusals: only its files are good for him. The step `find` writes it, from `words`
         "abliterated": True,  # False: a model that refuses is good for him
         "refuses": None,  # the path of the one file that is good for him although it refuses more often than the limit lets
         "maker_code": None,  # whether the program of the model's maker may run, in the judge's closed box: a yes goes from here to `archs.consent`, which is for every model, and a no stays, for this one
         "wait": None,  # `name` or `abliterated`: the question that he answered with a wait. It is not asked again
         "large": None,  # the file, `<repository>/<path>` or the path that he named, that is good for him although it is slow
         "official": None,  # the job (`overgear.archs`) of a model that runs on a written engine, when a night asks for the official one in its place (`upgradearch.judge`)
         "after_power_off": False}  # the next step may start although the PC went off with it
POLL_S = 5.0  # between two looks at a job that is waited for, and at the file of a pause
STOP_S = 180.0  # what a command or a job that is told to stop may take before it is killed: it stops an engine first, its own (`arms.KILL_GRACE_S`) or the launcher's (`launcher.STOP_WAIT_S`)
RETRY_S = 120.0  # before a step that failed is made once more
BUSY_S = 600.0  # before a step that found another measurement under way looks again
LOOK_S, LOOKS = 0.5, 80  # after a deletion: between two looks at the free bytes, and how often they are looked at before the next run
CONTEXT_STEP = 1024  # the longest context that a file holds is found to so many tokens
SILENT = "Aspetto che il sito dei modelli risponda."
SLOWLY = "anche se sarà lento"  # how an answer that takes a slow file ends
NO_FILE = "Aspetto che esca un file di questo modello che questo PC possa usare."
FROM_THE_DISK = {"disk_backed", "ssd_streaming"}  # what the launcher warns of an engine that reads the weights from the disk while it answers: llama.cpp's, and Strata's
SITE = ("huggingface.co", "www.huggingface.co", "hf.co")  # where the pages of the models are that he can name by their address
# What the address of a page of that site which is no model's has in the place of the maker.
SECTIONS = frozenset(("api", "blog", "collections", "datasets", "docs", "learn", "models", "organizations", "papers", "posts", "spaces", "tasks"))
BUMP_FAMILY = upgradeengines.FAMILY
BUMP_RUNS = 3  # how often a run of the bump that stopped (`batch.STOPPED_CODE`) is taken up again
ADOPT_TRIES = 3  # how often the engine that his chat starts while the model is installed is stopped
BUSY_TRIES = 3  # how often a step that found another measurement under way looks again in one run, before the upgrade waits
WENT_OFF = "the machine went off"  # both sentences of `powerlog.PowerOffError` say it (`powerlog.sentence`)
LOG_LINES = 15  # of a command that failed, for the journal
OPEN = ("pending", "running")  # the states of a phase that is not closed

_ID = re.compile(r"u[1-9][0-9]*")
_ADDRESS = re.compile(r"(?:(\w[\w+.-]*)://)?([^/?#\s]+)(\S*)")  # its scheme, its host and the rest: so is any name with no space
_ELSEWHERE = re.compile(r"[\w-]+(?:\.[\w-]+)+/[^/\s]+/\S+")  # an address with no scheme: an id has one `/`


class UpgradeError(ValueError):
    pass


class Refusal(UpgradeError):
    """Nothing was done, because of what he typed or of when he did, and the message says so in his language. `italian` is what a page that started the command shows him (`cli.guarded`): the message, unless that speaks
    of what is not on the page."""

    def __init__(self, says: str, italian: str | None = None):
        super().__init__(says)
        self.italian = italian or says


class _Held(UpgradeError):
    """Another process runs the upgrade."""


class AnswerError(Refusal):
    """A press that does nothing: its words are what he reads."""


ERRORS = (UpgradeError, PauseError, firemine_config.ConfigError, gate.GateError, batch.BatchError) + jobs.ERRORS


class Ask(Exception):
    """A question for the user: `what` is one of `QUESTIONS`, `says` the sentence, `answers` its ready answers without the last (`LAST`, `KEEP` for `discard`), each `(its words, what it changes of `asked`)`. The run
    after his answer begins at the step that asks, or at the step `again`. `names` is what a yes covers, in the record for whoever acts on it: what a deletion takes (`_covers`), the `step` that failed, whether the model is
    `installed` by now (`LEAVE` is the last answer then)."""

    def __init__(self, what: str, says: str, answers: list | tuple = (), again: str | None = None, **names):
        super().__init__(says)
        self.what, self.says, self.again, self.names = what, says, again, names
        self.answers = [*(words for words, _ in answers), KEEP if what == "discard" else LEAVE if names.get("installed") else LAST]
        if any(changes for _, changes in answers):
            names["asked"] = [changes for _, changes in answers]


class Waits(Exception):
    """The way on is outside this program: `says` is what it waits for, a whole sentence ("Aspetto che ..."). It goes in `rules` as `what`, a word of `PACE`, with the `gap` of the spec that would do better than wait.
    `what` is None for the wait that is over by itself, with the job that waits still there: the one for the turn. The next run begins at the step that waits, or at the step `again`."""

    def __init__(self, what: str | None, says: str, gap: int | None = None, again: str | None = None):
        super().__init__(says)
        self.what, self.says, self.gap, self.again = what, says, gap, again


class Ends(Exception):
    """The upgrade cannot be done, whatever is tried: the sentence that tells him why."""


class _Refused(Exception):
    """A file that `fetch` does not take: another one is in its place, or the site no longer has it or does not give it to everybody."""


def answered(ask: dict, number: int) -> dict:
    """What the program does when the user picks the answer `number` (from 1) of the question `ask` of a record: `{"state", "asked", "delete"}`. The last answer changes nothing and leaves the upgrade (`stopped`: the
    model of before stays; `done` when the new one is installed by now); any other lets it go on (`running`), with the changes `asked`. The state is None for `discard`, which changes none. `delete` has paths only for an
    answer that says so (`DELETES`): those that the question names, and of a `drafter` the one file that stands in the place of the answer. AnswerError for a number that is none of its answers."""
    answers, names = ask["answers"], ask["names"]
    if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= len(answers):
        raise AnswerError("questa domanda ha %s" % ("una sola risposta" if len(answers) == 1 else "%d risposte" % len(answers)))
    last, delete = number == len(answers), []
    if answers[number - 1].startswith(DELETES):
        delete = names["files"][number - 1:number] if ask["what"] == "drafter" else [*names["files"], *names["builds"]]
    leaves = "done" if names.get("installed") else "stopped"
    return {"state": None if STATE_OF.get(ask["what"], "asks") is None else leaves if last else "running", "asked": names["asked"][number - 1] if "asked" in names and not last else {}, "delete": delete}


def his_words(doc: dict, path: str) -> str | None:
    """What he said of the file `path`, which refuses, when he wants it all the same: the text of the answer that he pressed (`answered`), for the report of the phase `quality` and for its decision. An answer that names
    one file lets in that file alone, any other the whole model. None when he said neither."""
    said, asked = [given["text"] for given in doc["answered"] if given["what"] == "abliterated"], doc["asked"]
    return said[-1] if said and (not asked["abliterated"] or asked["refuses"] == path) else None


def _covers(items: list) -> dict:
    """The `names` of a question that a yes to deletes these items of `leftovers`: the paths, the bytes that are sure to be free then, and what each was when he was asked (`stats`), so that nothing else goes in its place."""
    return {"files": [item["path"] for item in items if item["kind"] == "model"], "builds": [item["path"] for item in items if item["kind"] == "build"], "bytes": leftovers.frees(items),
            "stats": {item["path"]: [item["bytes"], item["mtime_ns"]] for item in items}}


def _bytes(items: list) -> int:
    return sum(item["bytes"] for item in items)


def _much(size: int) -> str:
    """So many bytes as he reads them, in megabytes when it would be 0,0 GB."""
    return choose._gb(size) if size >= 10**8 else "%d MB" % math.ceil(size / 10**6)


def _above(path: str) -> str:
    """`path`, or the nearest folder above it that is there."""
    path = os.path.abspath(path)
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return path


def _small(says: str) -> str:
    """A sentence as the end of another."""
    return says[0].lower() + says[1:]


def _but_figures(says: str) -> str:
    """A sentence without its figures: a wait for 12,3 GB and one for 11,9 GB are the same wait."""
    return re.sub(r"\d[\d.,]*", "", says)


def missing_limits(root: str = "/") -> list[str] | None:
    """The clock limits against the power-offs that are installed and not in force, as he reads them (`firemine.limits`), [] when none is missing; None when nobody can say."""
    lacking = limits.missing(root)
    return None if lacking is None else [each["name"] for each in lacking]


def _for_the_limits(names: list[str]) -> Waits:
    """The wait for the clock limits `names`: one unit sets them when the PC starts, and another entry of the boot menu leaves it out."""
    return Waits("limits", "Aspetto che %s %s: riavvia il PC e scegli la voce normale nel menu di avvio." % ("torni" if len(names) == 1 else "tornino", choose._and(names)))


def _need_the_limits() -> None:
    """Raise the wait for a clock limit that is missing: `powerlog.guard` would refuse the card to every step."""
    names = missing_limits()
    if names:
        raise _for_the_limits(names)


def _site_answers() -> bool:
    """Whether the site of the models answers, asked once. An error of its own and "too many requests" are no answer; what else it refuses it has answered, and then what failed is not its fault."""
    try:
        hf.search("gguf", limit=1)
    except hf.HfError as error:
        return answers(error)
    return True


def answers(error: hf.HfError) -> bool:
    """Whether what the site said when a request failed is an answer: waiting does not mend it."""
    return error.status is not None and error.status != 429 and error.status < 500


def called(name: str, size: int | None, modified: str | None) -> str:
    """The model or the repository with the id `name` as he reads it in an answer: `Muse-Glimmer-1.5-30B, di meta-models (23,1 GB, novembre 2026)`, by the bytes of a file and the date of its last change. What is not
    known is left out."""
    date = re.match(r"(\d{4})-(0[1-9]|1[0-2])-", modified or "")
    known = [*([choose._gb(size)] if size else []), *(["%s %s" % (MONTHS[int(date[2]) - 1], date[1])] if date else [])]
    return "%s, di %s%s" % (choose.name_of(name), name.split("/")[0], " (%s)" % ", ".join(known) if known else "")


def _read(path: str):
    """The document of a JSON file, None when there is no such file; UpgradeError for one that cannot be read."""
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise UpgradeError("cannot read %s: %s" % (path, getattr(error, "strerror", None) or error)) from None


# ------------------------------------------------------------------ the dossier

def upgrades_root() -> str:
    return os.path.join(paths.lab_root(), UPGRADES_DIR)


class Upgrade:
    """The dossier of an upgrade, with what `jobs.submit`, `jobs.wait` and `jobs.announce` ask of a campaign: `dir` (its jobs are in `jobs/`), `state["slug"]` (its id), `add_job` and `journal`."""

    def __init__(self, directory: str):
        self.dir = directory
        self.state = {"slug": os.path.basename(directory), "invariants": {}}

    @classmethod
    def open(cls, upgrade_id: str) -> Upgrade:
        found = cls(os.path.join(upgrades_root(), upgrade_id))
        if not _ID.fullmatch(upgrade_id) or not os.path.isfile(os.path.join(found.dir, UPGRADE_FILE)):
            raise UpgradeError("no upgrade %r in %s (the ids look like u1, u2, ...)" % (upgrade_id, upgrades_root()))
        return found

    def read(self) -> dict:
        return _read(os.path.join(self.dir, UPGRADE_FILE))

    def write(self, doc: dict) -> None:
        """Write the record, and the user's report of it. The upgrade is what it is without the report, so what goes wrong there is for the journal."""
        fsio.write_json(os.path.join(self.dir, UPGRADE_FILE), doc)
        try:
            upgradereport.write(self.dir, doc)
        except Exception:
            self.journal("report", traceback.format_exc())

    def add_job(self, job_id: str) -> None:
        """A campaign lists its jobs in `stato.json`; an upgrade's are the files of `jobs/`, so there is nothing to list."""

    def journal(self, kind: str, text: str) -> None:
        """Append `## <ISO time> <kind>` and `text` to `DIARIO.md`, as a campaign's journal does: what a programmer needs and the user does not read."""
        self._append("## %s %s\n%s\n" % (_now(), kind, text.rstrip("\n")))

    def printed(self, line: str) -> None:
        """Append a line that a command printed to `DIARIO.md`, under its entry `command`. The terminal and the log of the job do not have it: it is English, and it can be a `next:` that is not the upgrade's."""
        self._append("    %s\n" % line)

    def _append(self, text: str) -> None:
        with open(os.path.join(self.dir, JOURNAL_FILE), "a", encoding="utf-8") as stream:
            stream.write(text)

    @contextlib.contextmanager
    def only_one(self) -> Iterator[None]:
        """Hold `RUN.lock` for the body of the `with`; `_Held` when another process has it. The system lets it go however the process ends."""
        with open(os.path.join(self.dir, RUN_LOCK), "a", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise _Held("upgrade %s is run by another process: wait for its job (its job files are in %s)" % (self.state["slug"], os.path.join(self.dir, "jobs"))) from None
            yield


def _every() -> list[Upgrade]:
    """The upgrades of the lab, the first one first."""
    root = upgrades_root()
    names = [name for name in (os.listdir(root) if os.path.isdir(root) else []) if _ID.fullmatch(name) and os.path.isfile(os.path.join(root, name, UPGRADE_FILE))]
    return [Upgrade(os.path.join(root, name)) for name in sorted(names, key=lambda name: int(name[1:]))]


def under_way(but: str | None = None) -> bool:
    """Whether an upgrade other than `but` is being made, asks or was paused. Nothing that waits is tried beside it: it would take its card, or its room on the disk. A record that cannot be read says nothing."""
    for made in _every():
        with contextlib.suppress(UpgradeError):
            if made.state["slug"] != but and made.read()["state"] in UNDER_WAY:
                return True
    return False


def _his_path(words: str) -> str | None:
    """The first part of the file that his words name, None when they name a model, as the name of a file that is not here does. Refusal for a path with no file, and for a file that is no model or not all of one."""
    path = os.path.abspath(os.path.expanduser(words))
    if not os.path.isfile(path):
        if words.startswith(("/", "~", "./", "../")):
            raise Refusal("Non c'è nessun file %s: scrivi il nome di un modello, o un file che c'è." % path, "In quel percorso non c'è nessun file.")
        return None
    try:
        classify.classify(path)
        return gguf.split_paths(path)[0]
    except (classify.Rejection, gguf.GgufError) as error:
        raise Refusal("%s non è un modello che si possa usare, o ne manca un pezzo." % path, "Di quel file manca una parte." if error.code == "missing_shard" else None) from None


def _his_page(words: str) -> tuple[str, str | None] | None:
    """The id of the repository and the quantization of the file that the address of a page names (`.../blob/main/<file>.gguf`, a folder, `...:Q4_K_M`), None when his words are no address. Refusal for a page that is
    not that of a model, or of another site."""
    address = _ADDRESS.fullmatch(words)
    scheme, host, rest = address.groups() if address else (None, "", "")
    if host.lower() not in SITE or (scheme or "https").lower() not in ("http", "https"):
        if scheme or _ELSEWHERE.fullmatch(words):
            raise Refusal("Prendo i modelli solo da huggingface.co: scrivi il nome del modello, o l'indirizzo della sua pagina su quel sito.")
        return None
    page = re.match(r"/(\w[\w.-]*)/([\w.-]*\w)", rest, re.ASCII)
    if page is None or page[1].lower() in SECTIONS:
        raise Refusal("Questo indirizzo non è la pagina di un modello: apri quella del modello e copia il suo indirizzo, oppure scrivi il suo nome.")
    named = filter(None, map(quantword.quant_of, re.split(r"[/?&=#:]", urllib.parse.unquote(rest[page.end():]))))
    return "%s/%s" % page.groups(), next(iter([*named][::-1]), None)


def _own_quant(path: str) -> str | None:
    """The quantization of a file that he named, as `new` takes it: the word of its name, else what its header says. None for one that says none, which no arm of a campaign would start (`arms.quant_matches`)."""
    return quantword.quant_of(path) or arms.file_type_name(classify.classify(path)["metadata"].get("general.file_type"))


def make(asked: dict) -> Upgrade:
    """The next `<lab>/upgrades/u<N>/`, with a record that has what was asked (`asked` holds keys of `ASKED`) and nothing done. The address of a page is the id of its repository from here on. A quantization among the words
    of the model, or that of the file of an address, is his as one that he gave apart is; the name of a repository is not his words. Refusal, and nothing made, for no words, a path with no model, an address that is
    not that of a model on the site, a campaign that does not exist, and a `quant` that is none or is not that of the file. What he typed is why, so he is told in Italian."""
    asked = {**ASKED, **asked}
    words = asked["words"] = (asked["words"] or "").strip() or None
    if asked["campaign"]:
        if words:
            raise Refusal("Scrivi un modello oppure --campaign, non tutti e due.")
        if asked["quant"] or asked["context"]:
            raise Refusal("Le misure di %s hanno già il loro file e il loro contesto: togli --quant e --context." % asked["campaign"])
        campaign.Campaign.open(paths.campaign_root(), asked["campaign"])
    elif words is None:
        raise Refusal("Manca il nome del modello.")
    elif path := _his_path(words):
        asked["path"] = path
        own = _own_quant(path)
        if own is None:
            raise Refusal("%s non dice com'è compresso: aggiungilo al suo nome, per esempio Modello-Q4_K_M.gguf." % path)
        if asked["quant"] and arms.normal_quant(asked["quant"]) != arms.normal_quant(own):
            raise Refusal("%s è in %s, non in %s." % (path, own, asked["quant"]))
    else:
        asked["words"], quant = _his_page(words) or (words, None if hf.REPOSITORY.fullmatch(words) else quantword.quant_of(words))
        asked["quant"] = asked["quant"] or quant
    if asked["quant"] and not re.search(r"\d", asked["quant"]):
        raise Refusal("«%s» non è un tipo di compressione: per esempio Q4_K_M." % asked["quant"], "Questa quantizzazione non esiste: lascia vuoto il campo, la sceglie il programma.")
    root = upgrades_root()
    os.makedirs(root, exist_ok=True)
    lock = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)  # two calls never get the same number
        made = Upgrade(os.path.join(root, "u%d" % (max((int(name[1:]) for name in os.listdir(root) if _ID.fullmatch(name)), default=0) + 1)))
        os.mkdir(made.dir)
    finally:
        os.close(lock)
    made.write({"id": made.state["slug"], "state": "running", "waits_for": None, "wait": None, "asked": asked, "steps": [], "ask": None, "notices": [],
                "questions": 0, "child": None, "brain": None, "model": None, "original": None, "find": {"model": None, "original": None}, "reference": None, "bump": None, "aged": None, "works": None, "drafter": None, "memory": None, "context": None, "files": [], "duel": None,
                "slug": asked["campaign"], "arch": None, "official": None, "campaigns": [], "rules": [], "remedies": [], "brought": [], "uses": [], "answered": [], "refused": [], "installed": None})
    return made


# ------------------------------------------------------------------ the hands

class Hands:
    """What a runner does on the machine; the tests give it other hands. `note` gets each line that a child prints, as it comes: it is for the journal (`Upgrade.printed`)."""

    def __init__(self, note: Callable[[str], None]):
        self.note = note

    def command(self, argv: list, started: Callable[[int], None] = lambda pgid: None) -> tuple[int, str]:
        """(exit code, what it printed) of `scripts/overgear <argv>`, as `script`."""
        return self.script(["scripts/overgear", *argv], started)

    def script(self, argv: list, started: Callable[[int], None] = lambda pgid: None) -> tuple[int, str]:
        """(exit code, what it printed) of a script of the repository, `argv[0]` its path there. It runs in a process group of its own, whose id `started` gets, so that whoever pauses the upgrade can end it whole; it
        ends with this process when that is stopped. It has neither this process's job (its status is not the child's to write) nor the variables of the session that started the upgrade (`handoff.refuse_own_driver`), and
        it shows no notice, nor does a job that it starts: the upgrade tells its own."""
        env = {name: value for name, value in os.environ.items() if not name.startswith("ANTHROPIC_") and name != campaign.ENV_JOB}
        env[notice.SWITCH] = "off"
        child = subprocess.Popen([os.path.join(trees.REPO_ROOT, argv[0]), *argv[1:]], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, start_new_session=True,
                                 encoding="utf-8", errors="replace")
        lines = []
        try:
            started(child.pid)
            for line in child.stdout:
                lines.append(line)
                self.note(line.rstrip("\n"))
            return child.wait(), "".join(lines)
        finally:
            if child.poll() is None:
                arms.stop_group(child, STOP_S)
            child.stdout.close()

    def wait(self, dossier, job_id: str) -> int:
        """The exit code of a job of the dossier once it has ended, `jobs.LOST_CODE` for one that was killed."""
        path = jobs._job_path(dossier, job_id)
        while (job := jobs.current(path, job_id))["state"] == "running":
            time.sleep(POLL_S)
        return job["exit_code"] if isinstance(job.get("exit_code"), int) else jobs.LOST_CODE


def _jobs(dossier) -> list[str]:
    """The ids of the jobs of a dossier, the first one first."""
    directory = os.path.join(dossier.dir, "jobs")
    found = [name.removesuffix(".json") for name in (os.listdir(directory) if os.path.isdir(directory) else []) if re.fullmatch(r"j[0-9]+\.json", name)]
    return sorted(found, key=lambda job_id: int(job_id[1:]))


def _these(items: list) -> str:
    """What an answer deletes, as he reads it under the list: `questi 3 file e 2 cartelle di prove`."""
    files, builds = (sum(item["kind"] == kind for item in items) for kind in ("model", "build"))
    folders = "cartella di prove" if builds == 1 else "cartelle di prove"
    if not files:
        return "questa " + folders if builds == 1 else "queste %d %s" % (builds, folders)
    return ("questo file" if files == 1 else "questi %d file" % files) + (" e %s %s" % ("una" if builds == 1 else builds, folders) if builds else "")


def _short_path(path: str) -> str:
    """A file as he reads it: its folder and its name."""
    return "/".join(path.split("/")[-2:])


def _end(text: str) -> str:
    return "\n".join(text.rstrip("\n").splitlines()[-LOG_LINES:])


# ------------------------------------------------------------------ the pause

class _Watch:
    """Looks for `PAUSE` while a run works, as the watcher of a batch does (`batch._Run.watch`). `asked`, whether a pause was asked for, tells the exit that comes of it from the one of somebody else's SIGTERM. Nothing is cut
    while `whole`."""

    def __init__(self, path: str):
        self.path, self.asked, self.whole = path, False, False
        self.guard = threading.RLock()  # what was asked and its signal are one step

    @contextlib.contextmanager
    def on(self) -> Iterator[None]:
        """Cut the body of the `with` when the file is there: a thread that finds it signals this one with SIGTERM, which `jobs.sigterm_unwinds` makes an exit here, so that a call that waits is cut too. Python lets a signal
        cut the main thread alone: in another one a pause is seen between two commands (`look`)."""
        self.asked, over = False, threading.Event()
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        looks = threading.Thread(target=self._look_on, args=(threading.get_ident(), over), name="overgear-pause", daemon=True)
        with jobs.sigterm_unwinds():
            looks.start()
            try:
                yield
            finally:
                with self.guard:
                    over.set()
                looks.join()  # a signal that it sent has been taken by then

    def _look_on(self, runner: int, over: threading.Event) -> None:
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})  # one that somebody sends to the process is for the thread of the runner, whose wait it has to cut
        while not over.wait(POLL_S):
            with self.guard:
                if over.is_set() or self.asked:
                    return
                if not self.whole and os.path.exists(self.path):
                    self.asked = True
                    signal.pthread_kill(runner, signal.SIGTERM)
                    return

    def look(self) -> None:
        """Between two things that the runner does, and that are not `whole` together, stop it when a pause was asked for: the thread looks only every `POLL_S`, and what was called can have taken the exit for its own."""
        with self.guard:
            self.asked = self.asked or not self.whole and os.path.exists(self.path)
        if self.asked:
            raise SystemExit(jobs.TERM_CODE)

    @contextlib.contextmanager
    def uncut(self) -> Iterator[None]:
        """The body of the `with` is `whole`: a pause waits for its end. It can be a part of another one."""
        with self.guard:
            before, self.whole = self.whole, True
        try:
            yield
        finally:
            self.whole = before


def _checked(doc: dict) -> dict:
    """BRAIN.json of the check of the model as the brain of overgear, {} before there is one."""
    made = doc["brain"] and doc["brain"]["id"]
    return made and _read(os.path.join(paths.lab_root(), "brains", made, "BRAIN.json")) or {}


def _batch(dossier: Upgrade, doc: dict) -> batch.Batch | None:
    """The batch of code jobs that an upgrade has come to: that of the exams of its brain, else the last one of its bump. None when there is none, and when a record on the way to it cannot be read, which is for the journal:
    what else works for the upgrade is stopped, and goes on later, all the same."""
    try:
        name, run = None, _checked(doc).get("exams_run")
        if run:
            name = exams.load_run(run)["batch"]
        elif doc["bump"]:
            data = bumpfile.load(doc["bump"]["id"])
            name = (data["final"] or data)["batch"]
        return batch.Batch.open(name) if name else None
    except (UpgradeError, exams.ExamError, bumpfile.BumpError, batch.BatchError) as error:
        dossier.journal("batch", "its batch is not known, and is left as it is: %s" % error)
        return None


def _alive(work: dict) -> bool:
    """Whether the process of a `child` of the record is there, and is the one that was started: a runner that was killed leaves its words behind, and later the number is another process's."""
    return gate.alive(work["pgid"]) and gate.start_ticks(work["pgid"]) == work["start_ticks"]


def _who_has_the_card(config: dict, stopped: str) -> list[str]:
    """What he reads of the video card once the upgrade in the folder `stopped` has stopped: what else of overgear needs it, with the command that stops it, and the model that the launcher keeps loaded. It is free only
    when there is none of them and the launcher answers. When another upgrade goes on, or has the turn now, no other work of overgear is named beside it: its own pause says what is left."""
    holder, works = None, {}
    with contextlib.suppress(FileNotFoundError):  # there has never been a batch
        holder = batch._holder()
    for path in paths.job_files():
        with contextlib.suppress(OSError, ValueError, KeyError):  # the file of a job that is being made
            job, place = jobs.current(path), os.path.dirname(os.path.dirname(path))
            if job["state"] == "running" and place != stopped:
                works[place] = shlex.join(job["argv"])
    upgrades = [os.path.basename(place) for place in works if os.path.dirname(place) == upgrades_root()]
    says = ["La scheda video serve a un altro modello che sto aggiungendo (%s). Per fermare anche quello: scripts/overgear upgrade --pause %s" % (name, name) for name in upgrades]
    if not upgrades:
        if holder and batch._BATCH_ID.fullmatch(holder):
            if not works.pop(os.path.join(batch.batch_root(), holder), None):  # no job of its own: that of a bump runs it, and ends by itself once it is paused
                works = {place: words for place, words in works.items() if words.split()[0] not in ("bump-run", "bump-repair")}
            says.append("La scheda video serve ai lavori sul codice dei motori (%s). Per fermarli: scripts/overgear batch pause %s" % (holder, holder))
        elif holder and not works:  # somebody typed it: one that a job runs is named by the job
            says.append("È in corso l'installazione di un motore, che può usare la scheda video finché non finisce.")
        says += ["Un altro lavoro di overgear è ancora in corso e può usare la scheda video finché non finisce: %s" % words for words in works.values()]
    status = launcher._status(launcher.launcher_url(config), config.get("api_key"))
    held, engine = (status or {}).get("gpu_reservation"), (status or {}).get("engine") or {}
    if held and not says:  # it is not that of a work that was named
        says.append("La scheda video è ancora usata da un comando avviato a mano (%s): fermalo nella finestra da cui è partito." % held["reason"])
    if engine.get("state") not in (None, "stopped", "failed"):  # it starts, it runs or it has not stopped yet
        says.append("Nel launcher è ancora caricato %s: per liberare la scheda video premi Ferma nella Panoramica di firemine." % engine["model_id"])
    return says or ["La scheda video è libera." if status else "firemine non risponde: non so se la scheda video è libera."]


# ------------------------------------------------------------------ the runner

class Runner:
    """The process that takes the upgrade of `directory` through its steps. `config` is the launcher's configuration, `hands` do what it decides, `note` gets the sentences for whoever looks on."""

    def __init__(self, directory: str, config: dict, hands: Hands, note: Callable[[str], None] = print):
        self.dossier, self.config, self.hands, self.note = Upgrade(directory), config, hands, note
        self.doc: dict = {}
        self.watch = _Watch(os.path.join(directory, PAUSE_FILE))
        self.headers: dict[str, dict] = {}  # the descriptor of each file that was looked at
        self.reading: dict = {}  # the machine as a start of the launcher finds it (`_look_at_the_machine`)
        self.card = 0  # the bytes of the card that an engine may hold there
        self.held = contextlib.ExitStack()  # what a run lets go when it ends: the turn
        self.last: list | None = None  # the last command of the campaign that ended well
        self.searches = 0  # how often the search for more speed failed in this run
        self.moved = False  # whether an engine was moved for a campaign that none of them ran
        self.step: str | None = None  # the one that is made now

    @functools.cached_property
    def app(self):
        return firemine_cli.local_app(self.config)

    def run(self, until: str | None = None) -> dict:
        """Make the steps that are not done, up to `until` when it is given, and return the record. An upgrade that asks, was paused or has ended is left as it is, but for a works check that judged nothing (`_try_again`). With `until` somebody is waiting for the answer: a step that
        fails is left to the next run, and not made once more after `RETRY_S`, and the turn (`_take_the_turn`) is not waited for, because nothing is downloaded or measured up to there. A pause and a SIGTERM end what runs
        (`_Watch.on`); the turn is let go once it is stopped."""
        with self.dossier.only_one(), self.held:
            self.doc = self.dossier.read()
            if self.doc["state"] == "waits" and upgradeengines.same_boot(self.doc) and not os.path.exists(self.watch.path):
                self.note(self.doc["waits_for"])  # nothing but a restart of the PC ends that wait
            elif self.doc["state"] in ("running", "waits"):
                try:
                    with self.watch.on():
                        self.watch.look()
                        self._begin()
                        if self._steps(until) and self._phases():
                            self._finish()
                        self.watch.look()  # one that comes as the run ends is not left for the next run
                except SystemExit:
                    if not self.watch.asked:
                        raise
                    self._paused()
            elif upgradeengines.unjudged(self.doc):
                try:
                    with self.watch.on():
                        self.watch.look()
                        self._try_again()
                except SystemExit:
                    if not self.watch.asked:
                        raise
                    self._paused()
            return self.doc

    def _phases(self) -> bool:
        """Take the campaign from its first phase to the adoption, each phase a step of the record as those before it are. Whether the model is adopted: False when a question, a wait or a pause stopped it. The adoption is
        the end: the campaign is not asked what follows. The search for more speed that is part of the installation comes before it, once the baseline is decided (`upgrademeasure.searches`)."""
        if self.doc["asked"]["campaign"]:
            self._in_the_list()
        while True:
            if self.doc["slug"] is None and not self._make("campaign", once=False):  # the file of the last one refused too much
                return False
            made, said = self._opened(), {step["name"]: step["state"] for step in self.doc["steps"]}
            # one that is closed and still `running` in the record: the runner was killed before it said so
            name = next((name for name in campaign.PHASES if made.phase_status(name) in OPEN or said.get(name) == "running"), None)
            if name is None:
                break
            if said.get(SEARCH) != "done" and name == "profile" and upgrademeasure.searches(self, made):
                name = SEARCH
            if not self._make(name, once=False):
                return False
        if made.phase_status("adopt") != "done":  # somebody closed the campaign without it
            self._ask(Ask("failed", "Le misure di questo modello sono finite senza che sia stato installato.", step="adopt"))
        return self.doc["state"] == "running"

    def _finish(self) -> None:
        """What comes after the adoption, and the end of the upgrade. The model is installed by now, and nothing here takes that back."""
        self.watch.look()  # a pause that waited for the adoption
        if self.doc["asked"]["brain"]:
            if (self.doc["brain"] or {}).get("state") not in ("done", "kept"):
                self._move_the_brain()
            self.doc["works"] = upgradeengines.tried(self.doc["brain"])  # its first step is the same check
            self.watch.look()
        elif not any(step["name"] == "works" and step["state"] == "done" for step in self.doc["steps"]):
            self._try_the_model()
            self.watch.look()
        self.doc["installed"] = self._what_was_installed()
        if self.doc["asked"]["official"]:
            upgradearch.replace(self)
        self._close("done", self._installed())

    def _try_the_model(self) -> None:
        """The step `works`: one real tool call of the model that was adopted, in this process. Nothing that comes of it takes the installation back. A check that a pause cut goes on in the next run."""
        self._say("works", "running", upgradeengines.WORKS)

        def begun(works: dict) -> None:
            self.doc["works"] = works
            self._write()

        self.doc["works"] = upgradeengines.check(self.doc["works"], upgradereport.adopted(self.doc)["arm"]["model_id"], self.config, self.note, begun)
        self._say("works", "done", upgradeengines.said(self.doc["works"])[0])

    def _try_again(self) -> None:
        """Make the works check of an upgrade that has ended anew, when the one before judged nothing. It changes `works` of the record, and with it the report, and never the state or the steps."""
        self.doc["works"] = upgradeengines.check(None, self.doc["works"]["model"], self.config, self.note, lambda begun: None)
        self._write()

    def _move_the_brain(self) -> None:
        """Have the model that was adopted checked as the brain of overgear and, when it passes, made it (`overgear.brain`), in this process. A check that a pause cut goes on in the next run."""
        self._say("brain", "running", DOING["brain"])
        check = self.doc["brain"] or {"id": None, "model": upgradereport.adopted(self.doc)["arm"]["model_id"], "old": firemine_config.brain(self.config), "state": "checking", "switched_at": None, "why": None}
        try:
            from overgear import brain  # here: only an upgrade that was asked for it needs it

            if check["id"] is None:
                check["id"] = brain.new(brain.resolve(check["model"], self.config), self.config)
                self.doc["brain"] = check
                self._write()
            self.doc["brain"] = brain.run(check["id"], self.config, self.note)
        except Exception as error:
            self.dossier.journal("brain", traceback.format_exc())
            self.doc["brain"] = {**check, **_checked(self.doc), "state": "stopped", "why": str(error)}
        ends = {"done": "Il modello scelto è il motore di overgear", "kept": "Il motore di overgear resta quello di prima: il modello scelto non ha superato la prova"}
        self._say("brain", "done", ends.get(self.doc["brain"]["state"], "La prova del motore di overgear non è finita"))

    # ---- the pause

    def _paused(self) -> None:
        """Stop what works for this upgrade, by its kind (`_wait_or_stop`), and ask him whether it goes on (`paused`); a question or an end that the run came to stays. A batch of code jobs is paused, and the process that
        runs it ends by itself: an attempt that a SIGTERM cuts would count against its driver. GateError when something is still there after a SIGKILL: nothing is written then, and the next `--pause` tries again."""
        ours = _batch(self.dossier, self.doc)
        works, held = self._at_work(ours), ours is not None and batch._holder() == ours.id
        if held:
            with contextlib.suppress(batch.BatchError):  # it ended this moment
                batch.pause(ours.id)
        for work in works:
            self._wait_or_stop("pause", work, within_s=STOP_S if held else 0.0)
            if work["job"]:
                jobs.current(work["job"])  # one that had to be killed: its file says so, and what it left in its scope is stopped
        if self.doc["state"] in ("running", "waits"):
            self._unsay()
            self.doc["child"] = None
            self._ask(Ask("paused", "Questo aggiornamento è fermo.", [("Continua", {})], installed=upgradereport.adopted(self.doc) is not None))
        else:
            self._child(None)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.watch.path)
        if self.doc["state"] == "paused":
            for says in _who_has_the_card(self.config, self.dossier.dir):
                self.note(says)

    def _wait_or_stop(self, kind: str, work: dict, within_s: float = 0.0) -> None:
        """Bring something that works for this upgrade to its end, which goes in the journal as `kind`. What adopts is waited for, however long it takes: half an installation costs more than that. Anything else has `within_s`
        to end by itself; then it gets a SIGTERM, and has `STOP_S` to stop its engine and unwind before it is killed."""
        if adopts(work["argv"]) and _alive(work):
            self.note("Aspetto che finisca l'installazione.")
            within_s = math.inf
        end = time.monotonic() + within_s
        while _alive(work) and time.monotonic() < end:
            time.sleep(jobs.POLL_S)
        self.dossier.journal(kind, "%s: %s" % (shlex.join(work["argv"]), gate.stop_leftover(work, grace_s=STOP_S)))

    def _at_work(self, ours: batch.Batch | None) -> list[dict]:
        """What works for this upgrade now, each as the `child` of the record: that one, and every running job of its duels, its bump, its batch `ours` and its campaign. A command that was cut can have left a job that nobody
        had written down yet, and the jobs that a batch or a check runs in are their own."""
        doc = self.doc
        works, places = [doc["child"]] if doc["child"] else [], [ours.dir] if ours else []
        if doc["bump"]:
            places.append(bumpfile.bump_dir(doc["bump"]["id"]))
        if doc["slug"]:
            places.append(os.path.join(paths.campaign_root(), doc["slug"]))
        for path in paths.job_files():
            place = os.path.dirname(os.path.dirname(path))
            if place in places or place.startswith(os.path.join(duel.duel_root(), doc["id"] + "-")):
                job = jobs.current(path)
                if job["state"] == "running" and path not in [work["job"] for work in works]:
                    works.append({"argv": job["argv"], "pgid": job["pgid"], "start_ticks": job["pid_start"], "job": path})
        return works

    def _begin(self) -> None:
        """What a run does first: a command that a runner left running when it was killed is ended (two downloads of one file would write in one place; a job goes on, and its step waits for it), and the session that
        started this process, if one did, is not the driver of what follows."""
        os.sync()  # btrfs counts what was deleted, by an answer or by him, as free only from its next commit on, which is up to 30 s away: this makes one
        for name in [name for name in os.environ if name.startswith("ANTHROPIC_")]:
            del os.environ[name]
        child, asked = self.doc["child"], self.doc["asked"]
        if child and child["job"] is None:
            self._wait_or_stop("leftover", child)
        if asked["after_power_off"]:
            os.environ[powerlog.ENV_FLAG] = "1"  # the children have it, and the first of them that takes the card uses it up (`powerlog.guard`)
            asked["after_power_off"] = False
        self._unsay()
        self.doc.update(state="running", child=None)
        self._write()

    def _take_the_turn(self) -> None:
        """Wait for the turn of this upgrade, and hold it until `run` ends. One is made at a time in the lab: what one downloads would slow what another measures, and two of one model would write in one file."""
        self.held.enter_context(gate.gpu_lock(os.path.join(upgrades_root(), RUN_LOCK), lambda _: self._wait(Waits(None, "Aspetto di finire con l'altro modello che sto aggiungendo."))))
        self.doc.update(state="running", waits_for=None)

    def _end_the_night(self) -> None:
        """End the night that works alone: a model that he adds comes first. The record says `running` before, so that a night that begins now sees it before its first step (`night.in_the_way`)."""
        from overgear import night  # here: night imports this module

        self._write()
        night.stop(night.INSTALL, self.note)

    def _steps(self, until: str | None) -> bool:
        """Whether every step is done; False when one stopped the run, or it was the last that was wanted. Every run makes `limits` again: days can have gone by since the last one, and what it looks at changes. So does the engine that was moved for the model, when the move was undone by hand since. A campaign
        that is taken up needs no model found and no file chosen."""
        if until is None:
            self._take_the_turn()
            self._end_the_night()
        again = ["limits", *(["bump"] if self._bump_state() in ("undoing", "undone") else [])]
        done = [step["name"] for step in self.doc["steps"] if step["state"] == "done" and step["name"] not in again]
        for name in STEPS[:1] if self.doc["asked"]["campaign"] else STEPS:
            if name not in done and not self._make(name, once=until is not None):
                return False
            if name == until:
                return False
        return until is None  # a campaign that is taken up has no step `until`, and its phases are its job's

    def _make(self, name: str, once: bool) -> bool:
        """Make one step; False when the run ends with it. An error of this program is a failure of the step too: nobody is there to read a traceback."""
        self.step, tries = name, collections.Counter()
        while True:
            self._say(name, "running", DOING[name])
            try:
                if name in campaign.PHASES:
                    self._phase(name)
                else:
                    self._say(name, "done", getattr(self, "_" + name)())
                if (self.doc["wait"] or {}).get("step") == name:  # what it waited for is there
                    self._goes_on()
                return True
            except Ask as ask:
                self._ask(ask)
            except Waits as waits:
                self._wait(waits, name)
            except Ends as end:
                self._close("failed", str(end))
            except Exception as error:
                if self._fell(name, error, once, tries):
                    continue
            return False

    def _fell(self, name: str, error: Exception, once: bool, tries: collections.Counter) -> bool:
        """What an exception of the step `name` means, one that is neither a question nor a wait, once the journal has it: whether the step is made again. While a clock limit is missing nothing that takes the card can go
        well, so that is looked at before anything else. With `once` a step that fails is left to the next run. A search or a download that fails twice has not failed when the site does not answer. Nor has a step that
        another measurement is in the way of, or whoever has the card: it looks again every `BUSY_S`, `BUSY_TRIES` times, and then the upgrade waits. `tries`: how often each of the two happened to this step in this run
        (`failed`, `busy`)."""
        self.dossier.journal("error", "%s\n%s" % (name, traceback.format_exc()))
        names = missing_limits()
        if names:
            self._wait(_for_the_limits(names), name)
        elif WENT_OFF in str(error):
            self._ask(self._went_off(name))
        elif upgradeengines.stuck(str(error), self.config):
            self._wait(Waits("card", upgradeengines.CARD), name)
        elif tries["failed"] and str(error).startswith(("find ", "fetch ", "arch run ")) and not _site_answers():
            self._wait(Waits("site", SILENT), name)
        elif not once and (in_the_way := remedies.in_the_way(str(error))):
            waits, waited = in_the_way
            if tries["busy"] == BUSY_TRIES:
                self._wait(Waits("busy", waits + "."), name)
                return False
            tries["busy"] += 1
            self._rule("busy", waited)
            self._say(name, "running", waits)
            time.sleep(BUSY_S)
            return True
        elif tries["failed"]:
            self._ask(self._failed_twice(name))
        else:
            self.note("Non ci sono riuscito: ci riprovo tra poco.")
            if not once:
                tries["failed"] += 1
                time.sleep(RETRY_S)
                return True
        return False

    def _failed_twice(self, name: str) -> Ask:
        """The question `failed` about the step `name`, which did not succeed when it was made once more either."""
        return Ask("failed", "Questo passo non è riuscito, nemmeno la seconda volta: «%s»." % DOING[name], [("Riprova", {})], step=name)

    def _went_off(self, name: str) -> Ask:
        """The question `power`: when the PC went off by itself, as far as `powerlog` knows, and that the upgrade was at the step `name`."""
        moments, twice = [moment for moment in (powerlog._moment(item.get("at")) for item in powerlog.standing()["pending"]) if moment], powerlog.repeated() is not None
        says = "Il PC si è spento da solo" + (" due volte in %d ore" % powerlog.REPEAT_HOURS if twice else "")
        if moments:
            last = max(moments)
            says += "%s il %d %s alle %s" % (", l'ultima" if twice else "", last.day, MONTHS[last.month - 1], last.strftime("%H:%M"))
        return Ask("power", "%s. Ero a questo passo: «%s»." % (says, DOING[name]), [("Riprova una volta", {"after_power_off": True})])

    def _where(self) -> str:
        """The step that the upgrade has come to: the one that the record does not say done, else the one after the last. `limits` is not one: every run makes it again."""
        doc = self.doc
        search = campaign.PHASES.index("profile")
        names = [*([] if doc["asked"]["campaign"] else STEPS[1:]), *campaign.PHASES[:search], SEARCH, *campaign.PHASES[search:], "brain" if doc["asked"]["brain"] else "works"]
        last = next((step for step in reversed(doc["steps"]) if step["name"] != "limits"), None)
        if last:
            return last["name"] if last["state"] != "done" else names[min(names.index(last["name"]) + 1, len(names) - 1)]
        if doc["slug"]:  # a campaign that was taken up, which has made its phases without this record
            with contextlib.suppress(campaign.CampaignError):
                return next((name for name in campaign.PHASES if self._opened().phase_status(name) in OPEN), names[0])
        return names[0]

    # ---- the record

    def _write(self) -> None:
        self.dossier.write(self.doc)

    def _say(self, name: str, state: str, says: str) -> None:
        """Write what a step is doing, or what came of it, where he reads it: the record, the status of the job, the log."""
        steps = self.doc["steps"]
        at = next((number for number, step in enumerate(steps) if step["name"] == name), len(steps))
        steps[at:at + 1] = [{"name": name, "state": state, "says": says, "at": _now()}]
        self._write()
        jobs.set_status(says)
        self.note(says)

    def _notice(self, says: str) -> None:
        """Tell him something on his desktop, and keep it in the record."""
        self.doc["notices"] = [*self.doc["notices"], {"at": _now(), "says": says}][-MAX_NOTICES:]
        self._write()
        notice.tell("overgear", says)

    def _rule(self, what: str, says: str, gap: int | None = None, names: list | tuple = ()) -> None:
        """Keep for the report what a rule decided in place of a question for a programmer. `names` is what it is about, for the report too: files, engines, arms, options, whose names say nothing to him."""
        rule = {"what": what, "says": says, "gap": gap, **({"names": list(names)} if names else {})}
        if rule not in [{key: value for key, value in kept.items() if key != "at"} for kept in self.doc["rules"]]:
            self.doc["rules"].append({"at": _now(), **rule})
            self._write()

    def _open(self, ask: Ask) -> dict:
        """The question as the record has it, with the number of the last one that was asked."""
        return {"id": "%s-q%d" % (self.doc["id"], self.doc["questions"]), "what": ask.what, "says": ask.says, "names": ask.names, "answers": ask.answers}

    def _ask(self, ask: Ask) -> None:
        """Put a question in the record and tell him. It stops the upgrade (`asks`), but for those that `STATE_OF` names; one that `QUESTIONS` has no words for is told by no notice, and he finds it on the page."""
        self._back_to(ask.again)
        self.doc["questions"] += 1
        self.doc.update(state=STATE_OF.get(ask.what, "asks") or self.doc["state"], wait=None, ask=self._open(ask))
        if QUESTIONS[ask.what] is None:
            self._write()
        else:
            self._notice("Serve una tua risposta per %s: %s." % (upgradereport.title(self.doc), QUESTIONS[ask.what]))
        for line in (ask.says, *("  " + path for what in ("files", "builds") for path in ask.names.get(what, [])), *("%d. %s" % numbered for numbered in enumerate(ask.answers, 1))):
            self.note(line)

    def _wait(self, waits: Waits, step: str | None = None) -> None:
        """Put what the upgrade waits for in the record, and tell him. `step` is the one that waits, else the one that the upgrade has come to: once it is made the wait is over (`_make`). For a clock limit that is `limits`,
        which every run makes first. What waits is tried again and again, and is news once: a run that comes to the same wait writes when it did, and the figures of now. With a word (`Waits.what`) the question `waits`
        stands beside it, so that he can have it tried now or leave the model."""
        self._back_to(waits.again)
        if self.doc["waits_for"] != waits.says:
            self._unsay()
        says = "%s: %s" % (upgradereport.title(self.doc), waits.says)
        told = [_but_figures(each["says"]) for each in self.doc["notices"][-1:]] == [_but_figures(says)] and (self.doc["wait"] is not None or waits.what is None)
        self.doc.update(state="waits", waits_for=waits.says)
        if waits.what:
            if not told:
                self.doc["questions"] += 1
            self.doc.update(wait={"what": waits.what, "step": "limits" if waits.what == "limits" else step or self._where(), "tried": _now(),
                                  **({"boot_id": powerlog.boot_id()} if waits.what == "card" else {})}, ask=self._open(Ask("waits", PACE.get(waits.what, ALWAYS), [(NOW, {})])))
            self._rule(waits.what, waits.says, waits.gap)
        if told:
            self._write()
        else:
            self._notice(says)
        self.note(waits.says)

    def _unsay(self) -> None:
        """Take out of the record what the upgrade waited for, and the question beside it: it is tried again, or was left. `wait` stays, so that a run that comes to the same wait does not tell him twice."""
        self.doc["rules"] = [rule for rule in self.doc["rules"] if rule["says"] != self.doc["waits_for"]]
        self.doc.update(waits_for=None, ask=None)

    def _goes_on(self) -> None:
        """Tell him that the upgrade goes on: what it waited for is there, or its runner was gone and another one takes it up."""
        self.doc["wait"] = None
        self._notice("%s riprende da dove era: %s." % (upgradereport.title(self.doc), _small(DOING[self._where()])))

    def _back_to(self, name: str | None) -> None:
        """Take the step `name` and those after it out of the record: the next run makes them again."""
        names = [step["name"] for step in self.doc["steps"]]
        if name in names:
            del self.doc["steps"][names.index(name):]

    # ---- his answer, and the end

    def press(self, ask_id: str, number: int) -> str:
        """Do what his answer `number` to the question `ask_id` says, and return the sentence that tells him so. The caller holds `RUN.lock`, and starts a run when the state is `running`. AnswerError when nothing was
        done: the question is not the open one, it has no such number, or what it was to delete is no longer what it was. Then the record is as it was, or has the question as it is asked now."""
        self.doc = self.dossier.read()
        ask = self.doc["ask"]
        if not ask or ask["id"] != ask_id:
            raise AnswerError(CHANGED)
        said = answered(ask, number)
        if ask["what"] == "waits" and said["state"] == "running" and under_way(self.doc["id"]):
            raise AnswerError(ONE_AT_A_TIME)
        items = self._still_there(ask, said["delete"]) if said["delete"] else []
        enough = items is None
        if "by_card" in ask["names"] and "words" in said["asked"]:
            upgradenames.keep(ask["names"]["by_card"], said["asked"]["words"])
        self.doc["answered"].append({"id": ask_id, "what": ask["what"], "answer": number, "text": ask["answers"][number - 1], "at": _now(), **({"says": ENOUGH} if enough else {})})
        self._unsay()
        self.doc["state"] = said["state"] or self.doc["state"]
        if said["state"] == "done":  # the model is installed, and he leaves the check of it as the brain where it is
            check = {**(self.doc["brain"] or {}), **_checked(self.doc)}
            if check and check["state"] not in ("done", "kept"):
                check.update(state="stopped", why="l'hai fermata tu")
            self.doc["brain"] = check or None
            self.doc["installed"] = self._what_was_installed()
        if "words" in said["asked"]:  # another model: nothing that was found, chosen or allowed for the one before is its own
            self.doc.update(model=None, original=None, arch=None, find={"model": None, "original": None}, reference=None, bump=None, aged=None, drafter=None, context=None, files=[], duel=None, slug=None, uses=[])
            self.doc["asked"].update({name: ASKED[name] for name in ("repo", "abliterated", "refuses", "large", "maker_code", "wait")})
            self._back_to("find")
        if said["asked"].get("refuses"):  # that file alone goes on, where it was counted
            self.doc.update(files=[ask["names"]["file"]], slug=ask["names"]["file"]["slug"])
        before = upgradelarge.taken(self)
        self.doc["asked"].update(said["asked"])
        if upgradelarge.taken(self) != before:  # a file that only the disk holds is not compared with the original, any other is
            self.doc["rules"] = [rule for rule in self.doc["rules"] if rule["says"] != upgradelarge.NO_DUEL]
            self._back_to("reference")
        self._write()
        self.dossier.journal("answer", "%s: %s" % (ask_id, ask["answers"][number - 1]))
        before = self._free()
        gone, kept = leftovers.remove(items or [], self.config)
        for item in kept:
            self.note("Resta %s: %s" % (item["path"], item["why"]))
        freed = "Ho liberato %s." % _much(self._given_back(ask, gone, before)) if gone else "Non ho tolto niente."
        if said["delete"]:
            self.dossier.journal("deleted", "\n".join(item["path"] for item in gone) or "nothing")
        if said["state"] is None:
            return GONE if said["delete"] and not items else freed
        if said["delete"] and not enough:
            self.note(freed)
        if said["state"] in leftovers.ENDED:
            self._close(said["state"])
            return "Lasciato stare: il modello resta installato." if said["state"] == "done" else "Lasciato stare: resta il modello di prima."
        return "%sVado avanti con %s." % (ENOUGH + " " if enough else "", upgradereport.title(self.doc))

    def _given_back(self, ask: dict, gone: list, before: int) -> int:
        """The bytes that the disk, which had `before` free, got back for the items `gone`, once it shows them. Others write and delete meanwhile, so it is held between what was sure to come back and the size of what went."""
        os.sync()  # as in `_begin`
        for _ in range(LOOKS if ask["what"] == "disk" else 0):  # a disk that shows it later than that: the run that this answer starts looks at once
            if self._lacks(ask["names"]["needed"]) <= 0:
                break
            time.sleep(LOOK_S)
        return min(max(self._free() - before, leftovers.frees(gone)), _bytes(gone))

    def _still_there(self, ask: dict, wanted: list) -> list[dict] | None:
        """The items to delete for the paths `wanted` of a question. The list that he was shown is made again first: when one of all that it names is in use by now, or is another file or another build, nothing goes, and
        he is asked again with what may go now (AnswerError). Nothing goes either, and there is nothing to ask, when what the question was about is over: the room is there (None), one drafter is left, or nothing that it
        names is on the disk any more; or when what is still there of it may go and makes too little room by now, which the next run says."""
        os.sync()  # as in `_begin`
        names, stats = ask["names"], ask["names"]["stats"]
        shown = [{"kind": kind, "path": path, "bytes": stats[path][0], "mtime_ns": stats[path][1]} for kind, which in (("model", "files"), ("build", "builds")) for path in names[which]]
        items = [*leftovers.models([item for item in shown if item["kind"] == "model"], self.config), *(leftovers.builds(time.time()) if names["builds"] else [])]
        there = {item["path"]: item for item in items if [item["bytes"], item["mtime_ns"]] == stats.get(item["path"])}
        among = names.get("among", [])
        if ask["what"] == "disk" and self._lacks(names["needed"]) <= 0:  # whatever has become of the list: his yes was to make this room
            return None
        enough = ask["what"] != "disk" or leftovers.frees(list(there.values())) >= self._lacks(names["needed"])  # something else may have filled the disk since
        if len(there) == len(stats) and all(map(os.path.isfile, among)) and enough:
            return [there[path] for path in wanted]
        if ask["what"] == "drafter" and sum(map(os.path.isfile, among)) < 2:
            return []
        now = {"disk": lambda: self._ask_for_room(names["needed"]), "drafter": lambda: self._ask_which(among), "discard": self._ask_what_is_left}[ask["what"]]()
        if now is None:
            may_go = [item["path"] for item in items]  # also a build that has lost a part since, which `there` leaves out
            if any(item["path"] not in may_go for item in leftovers.there(shown, self.config)):
                raise AnswerError(IN_USE)
            return []
        self._ask(now)
        self.note(upgradereport.question(self.doc)[-1])
        raise AnswerError(CHANGED)

    def _close(self, state: str, says: str | None = None) -> None:
        """The end of the upgrade, one of `leftovers.ENDED`: `says` tells him, None for the end that he chose himself. Then he is asked once whether what is left over may go."""
        upgrademeasure.leave(self)
        self._unsay()
        self.doc.update(state=state, wait=None)
        self._write()  # before the list is made: what an upgrade that has not ended brought is in use
        self._out_of_the_list()
        if says:
            self._notice(says)
        left = None if any(given["what"] == "discard" for given in self.doc["answered"]) else self._ask_what_is_left()
        if left:
            self._ask(left)
        self._hours()  # last: he has his notice by then, whatever becomes of it

    def _out_of_the_list(self) -> None:
        """Take the models that were tried and not installed out of the list of the launcher, where the intake of their campaigns put them: he chats with none, and their files may go. One that he uses since stays: it has a
        start or options of its own, is the brain, or the chat has it now."""
        for slug in self.doc["campaigns"]:
            with contextlib.suppress(campaign.CampaignError, FileNotFoundError):  # it was never made
                made = campaign.Campaign.open(paths.campaign_root(), slug)
                model = (made._read_json("intake.json") or {}).get("model") or {}
                entry = self.app.registry.get(model["id"]) if model.get("registered_now") and made.phase_status("adopt") != "done" else None
                if entry and not entry["options"] and entry["id"] not in (firemine_config.brain(self.config), launcher.ready_model(launcher.launcher_url(self.config), self.config.get("api_key"))):
                    self.app.registry.remove(entry["id"])
                    self.dossier.journal("list", "%s was not installed: it is no model of the launcher any more" % entry["id"])

    def _hours(self) -> None:
        """Write `ORE.md` of each campaign of the upgrade, where the hours of the card went (`overgear.hours`), and its first line in the journal. The upgrade ends as it does without it, so what goes wrong is for the
        journal too."""
        for slug in filter(None, dict.fromkeys([*self.doc["campaigns"], self.doc["slug"]])):  # one that was taken up is not in `campaigns`
            try:
                path, text = hours.write(campaign.Campaign.open(paths.campaign_root(), slug))
                self.dossier.journal("hours", "%s: %s" % (path, text.splitlines()[0]))
            except Exception:
                self.dossier.journal("hours", traceback.format_exc())

    def _in_the_list(self) -> None:
        """Put the model of a campaign that is taken up in the list of the launcher again, when the upgrade that left it took it out."""
        made = self._opened()
        path = made.state["invariants"]["model"]
        if made.phase_status("intake") not in OPEN and os.path.isfile(path) and phases._registered(self.app.registry, path) is None:
            self.app.registry.add(self.app.registry.describe(path))

    def _installed(self) -> str:
        """What he is told of the model that was adopted: its context, and how fast it writes text when that was measured."""
        made = campaign.Campaign.open(paths.campaign_root(), self.doc["slug"])
        says, tok_s = "%s token di contesto" % choose._number(made.state["invariants"]["context"]), self._writes_at(made)
        if tok_s is not None:
            says += ", %s token al secondo" % choose._number(tok_s, 1)
        return "%s è installato: %s." % (upgradereport.title(self.doc), says)

    def _writes_at(self, made: campaign.Campaign) -> float | None:
        """The tokens a second of the adopted arm when it writes text (`u2`), None when the series of the adoption did not measure it."""
        measured = (made._read_json(campaign.ADOPTED_FILE) or {}).get("launch") or {"sid": "", "arms": []}  # an older ADOPT.json does not name its series
        with contextlib.suppress(adopt.AdoptError):
            for row in adopt._alone_rows(made._read_json("series", measured["sid"], "RESULT.json"), measured["arms"], measured["sid"], ""):
                if row["workload"] == "u2":
                    return row["new"]
        return None

    def _what_was_installed(self) -> dict | None:
        """The model that was adopted, as the page shows it (`installed` of the record); None when somebody closed the phase by hand, and no ADOPT.json says what is installed. `pictures`: there is a projector of the model
        or of its original on the site, so it reads pictures; the launcher installs none."""
        made, adoption, pictures = self._opened(), upgradereport.adopted(self.doc), False
        if adoption is None:
            return None
        own, model_id = made.state["invariants"], adoption["arm"]["model_id"]
        try:
            pictures = any(self.doc["find"].values()) and any(repo["mmproj"] for repo in self._repos())
        except Exception:  # the model is installed, whatever became of what was found
            self.dossier.journal("pictures", traceback.format_exc())
        return {"model_id": model_id, "name": self.doc["model"] or choose.model_of(own["model"]) or os.path.basename(own["model"]), "file": own["model"], "quant": own["quant"], "context": own["context"],
                "engine": adoption["start"]["engine"], "tok_s": self._writes_at(made), "brain": firemine_config.brain(self.config) == model_id, "pictures": pictures}

    def _failed(self, why: str) -> str:
        """What he is told of an upgrade that could not be done."""
        return "%s non si è installato: %s. Resta il modello di prima." % (upgradereport.title(self.doc), why)

    def _ask_what_is_left(self) -> Ask | None:
        """The question about what is left over when the upgrade has ended: the files that it brought, and the builds, as far as nobody uses them. None when there is nothing."""
        files, builds = leftovers.models([file for record in self.doc["brought"] for file in record["files"]], self.config), leftovers.builds(time.time())
        items = [*files, *builds]
        if not items:
            return None
        parts = [*(["un file scaricato per questo modello" if len(files) == 1 else "%d file scaricati per questo modello" % len(files)] if files else []),
                 *(["una cartella di vecchie prove" if len(builds) == 1 else "%d cartelle di vecchie prove" % len(builds)] if builds else [])]
        size = _much(leftovers.frees(items))
        return Ask("discard", "Sul disco restano %s che nessuno usa: %s." % (size, choose._and(parts)), [("%si file che non servono (%s)" % (DELETES, size), {})], **_covers(items))

    # ---- the children

    def _child(self, argv: list | None, pgid: int | None = None, start_ticks: int | None = None, job: str | None = None) -> None:
        """Write which process works for this one now, for whoever has to end it: the pause, and the next runner when this one is killed."""
        self.doc["child"] = argv and {"argv": argv, "pgid": pgid, "start_ticks": start_ticks, "job": job}
        self._write()

    def _command(self, argv: list, script: bool = False) -> tuple[int, str]:
        """(exit code, what it printed) of a command of overgear, or of a script of the repository."""
        part = self.watch.whole  # of something that no pause cuts

        def started(pgid: int) -> None:
            self._child(argv, pgid, gate.start_ticks(pgid))
            self.watch.whole = part or adopts(argv)  # any other one can be cut from here on: the record says which group it is

        self.watch.look()
        self.dossier.journal("command", shlex.join(argv))
        try:
            with self.watch.uncut():
                return (self.hands.script if script else self.hands.command)(argv, started)
        finally:
            self._child(None)

    def _done(self, argv: list, script: bool = False) -> str:
        """What a command printed that must succeed: UpgradeError with the end of it when it did not."""
        code, text = self._command(argv, script)
        if code:
            raise UpgradeError("%s: exit code %d\n%s" % (shlex.join(argv), code, _end(text)))
        return text

    def _running(self, dossier) -> str | None:
        """The job of the dossier that runs now."""
        return next((job_id for job_id in reversed(_jobs(dossier)) if jobs.current(jobs._job_path(dossier, job_id))["state"] == "running"), None)

    def _job(self, dossier, job_id: str, stopped: int | None = None) -> int:
        """Wait for a job of the dossier; its exit code, 0 or `stopped`: UpgradeError with the end of its log for another one, and for one that the machine's power-off is in the way of."""
        path = jobs._job_path(dossier, job_id)
        job = _read(path)
        self._child(job["argv"], job["pgid"], job["pid_start"], path)
        try:
            code = self.hands.wait(dossier, job_id)
        finally:
            if not self.watch.asked:  # the pause has it to stop
                self._child(None)
        log = ""
        with contextlib.suppress(OSError), open(job["log"], encoding="utf-8", errors="replace") as stream:
            log = _end(stream.read())
        if code and (code != stopped or WENT_OFF in log):
            raise UpgradeError("job %s of %s: exit code %d\n%s" % (job_id, dossier.state["slug"], code, log))
        return code

    # ---- limits

    def _limits(self) -> str:
        _need_the_limits()
        if launcher._status(launcher.launcher_url(self.config), self.config.get("api_key")) is None:
            raise Waits("launcher", "Aspetto che firemine torni a rispondere.")
        remedies.keep_the_record(self)
        return "Tutto pronto"

    def _adoption(self) -> str | None:
        """That another process adopts the model of a campaign now, as a sentence. The record and the recipes were clean when it began (`adopt` refuses otherwise): what changes is its own to commit, and with nothing left to
        commit it would undo the installation."""
        root = paths.campaign_root()
        for slug in os.listdir(root) if os.path.isdir(root) else []:
            with contextlib.suppress(campaign.CampaignError):  # what is no campaign
                adopting = campaign.Campaign.open(root, slug)._adopting()
                if adopting:
                    return "%s: %s" % (slug, adopting)
        return None

    def _changed(self, *words: str) -> bool:
        """Whether `git status` with these words lists a file of the repository."""
        return bool(adopt._git(trees.REPO_ROOT, "status", "--porcelain", *words).stdout.strip())

    # ---- find

    def _name(self) -> str:
        """What the finds and the duel of this upgrade are called: its id, so that no upgrade writes over another's, and the model's name."""
        named = re.sub(r"[^a-z0-9]+", "-", choose.model_of(self.doc["asked"]["path"] or self.doc["asked"]["words"]).lower())
        return "-".join(filter(None, (self.doc["id"], named[:60].strip("-"))))

    def _search(self, which: str, query: str, *options: str) -> dict:
        """Make one of the two finds, `model` or `original`, and return what it found: nothing when the site has nothing."""
        name = self._name() + ("-original" if which == "original" else "")
        code, text = self._command(["find", *options, "--", name, query])
        nothing = code and "no GGUF repository found" in text
        if code and not nothing and "no repository lists a complete quantization" not in text:
            raise UpgradeError("find %s: exit code %d\n%s" % (name, code, _end(text)))
        self.doc["find"][which] = None if nothing else name
        return self._found(which)

    def _found(self, which: str) -> dict:
        """The document of one of the two finds, an empty one when the site had nothing."""
        name = self.doc["find"][which]
        return _read(os.path.join(find.find_root(), name, find.FIND_FILE)) if name else {"listed": [], "models": [], "repos": []}

    def _of(self, which: str) -> list:
        """The repositories of one of the two finds that are the model."""
        return choose.of(self._found(which), self.doc["original"]) if self.doc["original"] else []

    def _same(self) -> list:
        """The repositories of the model that he named; of a version of it that he named (`asked.repo`) that one alone or, when its page has no file of the model, those that were made from it."""
        repo, repos = self.doc["asked"]["repo"], self._found("model")["repos"]
        if repo is None:
            return self._of("model")
        return [each for each in repos if each["id"] == repo and choose.models([each])] or [each for each in repos if repo in [link["id"] for link in each.get("chain", ())]]

    def _repos(self) -> list:
        """The repositories of the model that he named and those of its original."""
        return [*self._same(), *self._of("original")]

    def _find(self) -> str:
        self.doc["refused"] = []  # each look at the site tries again what could not be downloaded
        if self.doc["asked"]["path"]:
            self.doc["model"] = choose.model_of(self.doc["asked"]["path"])
            self.doc["original"] = self._of_the_file()
        else:
            self.doc["original"] = self._named()
            self.doc["model"] = choose.name_of(self.doc["original"])
            self._check_files()
        if self.doc["original"]:
            self._search("original", choose.name_of(self.doc["original"]), "--originals", "--model=" + self.doc["original"])
        if not self.doc["asked"]["path"] and not self._offered():
            return upgradearch.ALONE
        return self._limits_of_the_download()

    @contextlib.contextmanager
    def _asking(self) -> Iterator[None]:
        """What the runner asks the site itself, in the body of the `with`, fails as the command `find` does."""
        try:
            yield
        except hf.HfError as error:
            raise UpgradeError("find %s: %s" % (self._name(), error)) from None

    def _of_the_file(self) -> str | None:
        """The id of the model that his file is, by its name; None when the site has nothing by that name."""
        name = self.doc["model"]
        with self._asking():
            return choose.nearest(find.Origins(hf.search(name, base_url=hf.BASE_URL), hf.BASE_URL).models(name), name) if name else None

    def _named(self) -> str:
        """The id of the model that he named, from what the site says of the repositories with his words (`choose.meant`), or the question `name`. One that he has chosen for the same words before is that one
        (`upgradenames.chosen`). When none that has a file for an engine is called so, those that have none are asked (`upgradearch.named`), then the cards (`upgradenames.by_card`), and one that is not out yet is
        waited for once he has said so (`asked.wait`). The find is made again, for the model's own name too, when that is not what he wrote: most who publish files of it call it so. It is made again for the models of
        a question too, of each of which he reads how large it is."""
        words, self.doc["asked"]["repo"] = self.doc["asked"]["words"], None
        repo = words if hf.REPOSITORY.fullmatch(words) else upgradenames.chosen(self)
        if repo:
            return self._of_the_repository(repo)
        query, question = choose.model_of(words), None
        found = self._search("model", query) if query else self._found("model")
        try:
            names = [choose.meant(found["models"], words)]
        except choose.Unsettled as why:
            self.dossier.journal("name", why.figures)
            if not why.names:
                with self._asking():
                    out = upgradearch.named(self)
                if out:
                    return out
                said_by_cards = upgradenames.by_card(self)
                if said_by_cards:
                    raise said_by_cards from None
                self._not_out(words)
            question, names, wait = why, why.names or self._listed(found), [] if why.names else [(WAIT_FOR_IT, {"wait": "name"})]
        if not names:
            raise self._unknown(words)
        if question or choose.typed(names[0]) != choose.typed(words):
            self._search("model", query, *("--model=" + name for name in names))
        if question:
            raise Ask("name", "Quale di questi è «%s»?%s" % (words, " " + upgradenames.ONLY_THE_NAME if wait else ""), [*((self._called(name), {"words": name}) for name in names), *wait])
        return names[0]

    def _of_the_repository(self, repo: str) -> str:
        """The id of the model that a repository is, by what the site says of it and of what it was made from (`find.Origins`). One without refusals is his choice of a version too (`asked.repo`). One that the site does not
        show can be gone, or behind an account: it is what others say of it who made files from it, and when nobody does, the question `name`."""
        with self._asking():
            shown = find._shown(hf.revision, repo, hf.BASE_URL)
            here = shown or {"repo": repo, "tags": [], "card": {}}
            said, = find.Origins([{"id": here["repo"], "tags": here["tags"], "downloads": 0}], hf.BASE_URL).models(here["repo"])
        if find.is_abliterated(here["repo"], here["tags"], here["card"]):
            self.doc["asked"]["repo"] = here["repo"]
            found = self._search("model", here["repo"])
            if not self._same():
                found = self._search("model", here["repo"].split("/")[1], "--model=" + here["repo"])
        else:
            found = self._search("model", choose.name_of(said["model"]), "--model=" + said["model"])
        if shown is None and repo.lower() not in [name.lower() for each in found["models"] for name in (each["id"], each["model"], *each["line"])]:
            self.doc["asked"]["repo"] = None
            raise self._unknown(repo)
        return said["model"]

    def _listed(self, found: dict) -> list[str]:
        """The models that a search found when none has all of his words, the most common first, two spellings of one name once: with the answer that waits at most `MAX_NAMES`."""
        names: dict[frozenset, str] = {}
        for name, _ in collections.Counter(each["model"] for each in found["models"]).most_common():
            names.setdefault(frozenset(choose.words(name)), name)
        return list(names.values())[:MAX_NAMES - 1]

    def _unknown(self, words: str) -> Ask:
        """The question `name` with no model to choose from; the wait for one that is not out yet when he has answered it so."""
        self._not_out(words)
        says, can_come = "Non trovo nessun modello che si chiami «%s»." % words, bool(choose.model_of(words))  # none is called `GGUF`, tomorrow either
        return Ask("name", "%s %s" % (says, upgradenames.ONLY_THE_NAME) if can_come else says, [(WAIT_FOR_IT, {"wait": "name"})] if can_come else [])

    def _not_out(self, words: str) -> None:
        """Raise the wait for a model that nobody has published, when he said that he waits for it."""
        if self.doc["asked"]["wait"] == "name":
            raise Waits("name", "Aspetto che «%s» esca." % words)

    def _called(self, name: str) -> str:
        """An answer of the question `name`, the id of a model or of a repository that is called as he said, as he reads it (`_described`): by the repository itself or by the plainest of the model that the find read, then
        the most downloaded, and with its maker alone when it read none. One of whose model nobody published a version without refusals says so: he would be asked about it next."""
        found = self._found("model")
        model = choose.meant(found["models"], name)
        if not any(each["abliterated"] for each in choose.of({**found, "repos": found["models"]}, model)):
            return "%s, di %s: nessuna versione senza rifiuti" % (choose.name_of(name), name.split("/")[0])
        read = [repo for repo in found["repos"] if repo["id"] == name] or choose.of(found, model)
        return self._described(name, min(read, key=lambda repo: (repo["beyond"], -repo["downloads"]), default=None))

    def _described(self, name: str, repo: dict | None, dated: bool = True) -> str:
        """The model or the repository with the id `name` as he reads it (`called`), by the repository `repo` of a find: the size of its largest file that the memory of this machine may hold, and when it was changed."""
        size = max((item["size"] for item in choose.models([repo] if repo else []) if item["fit"] != "disk"), default=None)
        return called(name, size, repo["modified"] if repo and dated else None)

    def _version(self) -> str:
        """How a sentence goes on after the name of the model when he named a version of it: ` nella versione di huihui-ai`."""
        repo = self.doc["asked"]["repo"]
        return " nella versione di %s" % repo.split("/")[0] if repo not in (None, self.doc["original"]) else ""

    def _published(self) -> list[dict]:
        """The files of the model (`choose.models`) that are abliterated, all of them when he took a model that is not."""
        return [item for item in choose.models(self._same()) if item["abliterated"] or not self.doc["asked"]["abliterated"]]

    def _offered(self) -> list[dict]:
        """The files of the model that are what he asked: the one that he took although it is slow; else those of `_published`, in his quantization when he named one."""
        asked, good = self.doc["asked"], self._published()
        return [item for item in choose.models(self._same()) if choose._place(item) == asked["large"]] or [
            item for item in good if not asked["quant"] or self._is_his(item)]

    def _usable(self, items: list) -> list:
        """The files without those that could not be had since the last look at the site."""
        return [item for item in items if choose._place(item) not in self.doc["refused"]]

    def _check_files(self) -> None:
        """What the find alone says of the files of the model, asked before anything is downloaded."""
        asked, every, good = self.doc["asked"], choose.models(self._same()), self._published()
        if not every:
            with self._asking():
                if not asked["official"] and upgradearch.hopes(self):
                    return
            raise Waits("name", upgradearch.FILES_WILL_COME)
        if not good:
            others = [repo for repo in self._found("model")["repos"] if repo["abliterated"] and choose.models([repo])]  # of another model: this one has none
            answers = [("Usa %s" % self._described(repo["id"], repo, dated=False), {"words": repo["id"]}) for repo in sorted(others, key=lambda repo: -repo["downloads"])[:1]]
            if asked["wait"] == "abliterated":
                raise Waits("name", "Aspetto una versione di «%s» senza rifiuti." % self.doc["model"])
            wait = [] if answers else [(WAIT_FOR_A_VERSION, {"wait": "abliterated"})]  # a question has three answers at most
            raise Ask("abliterated", "Di %s non trovo nessuna versione a cui siano stati tolti i rifiuti." % self.doc["model"],
                      [*answers, ("Installa %s così com'è" % self.doc["model"], {"abliterated": False}), *wait])
        if asked["large"] not in map(choose._place, every):
            asked["large"] = None  # his yes was for that file, and the site no longer has it
        if not asked["large"] and all(item["fit"] == "disk" for item in self._offered()):
            raise self._none_of_his("Nessuno pubblica %s%s in %s." % (self.doc["model"], self._version(), asked["quant"]))

    def _none_of_his(self, says: str) -> Exception:
        """What to raise when no file that is what he asked can be taken without a word of his, by what the find says of each: the question about a slow file, beside one that is not when there is one; the question `context`,
        which `says` what is wrong with his, when only others are left; the wait for a file when none is. When only the disk holds what is left, `upgradelarge.question` says which."""
        quant, offered, good = self.doc["asked"]["quant"], self._usable(self._offered()), self._usable(self._published())
        near: dict[str, dict] = {}  # by quantization, the files that this machine holds, the nearest to his first
        for item in sorted((item for item in good if item["fit"] != "disk"), key=lambda item: (abs(choose.bits(item["quant"]) - choose.bits(quant)) if quant else 0, -item["size"])):
            near.setdefault(choose._word(item["quant"]), item)
        others = [self._other(item) for item in itertools.islice(near.values(), 2)]
        if not others:
            return upgradelarge.question(self, [*sorted(offered, key=lambda item: item["size"]), *sorted((item for item in good if item not in offered), key=lambda item: item["size"])])
        return self._slow(min(offered, key=lambda item: item["size"]), others[0]) if offered else Ask("context", says, others)

    def _other(self, item: dict, context: int | None = None, slow: bool = False) -> tuple[str, dict]:
        """The answer that takes a file of another quantization than he asked for, at `context` when it holds none of those that the rules try, and although it is `slow`."""
        word, his = choose._word(item["quant"]), [each["size"] for each in self._offered()]
        words, changes = ("Usa un file più piccolo (%s, %s)" if his and item["size"] < min(his) else "Usa %s (%s)") % (word, choose._gb(item["size"])), {"quant": word, "large": None}
        if context:
            words, changes = "%s con %s token di contesto" % (words, choose._number(context)), {**changes, "context": context}
        if slow:
            self._how_slow()
            words, changes = "%s, %s" % (words, SLOWLY), {**changes, "large": choose._place(item)}
        return words, changes

    def _over_the_limit(self, counted: list[dict]) -> Ask:
        """The question `abliterated` when every file refuses more often than the limit lets: whether to install the one that refuses the fewest. `counted` are entries of `files` with what was counted of each beside
        them: `refusals` of `prompts` requests, and the `slug` of the campaign that counted them. With his yes that file is the only one left, in that campaign, and the answer is his word for it (`his_words`)."""
        fewest = min(counted, key=lambda entry: entry["refusals"] / entry["prompts"])
        return Ask("abliterated", "Tutti i file di %s che ho provato rifiutano ancora troppe richieste." % (self.doc["model"] or upgradereport.title(self.doc)),
                   [("Installa %s così com'è (%d rifiuti su %d)" % (os.path.basename(fewest["path"]), fewest["refusals"], fewest["prompts"]), {"refuses": fewest["path"]})], file=fewest)

    def _slow(self, item: dict, other: tuple[str, dict] | None = None, context: int | None = None) -> Ask:
        """The question about a file that does not stay in the memory: `large` when no file of the model does; `context` when it is what he asked for that does not, with `other`, the answer that takes a file that does. His
        yes is for `context` too, the longest that the file runs at, when it runs at none of those that the rules try."""
        asked, word = self.doc["asked"], choose._word(item["quant"])
        self._how_slow()
        his = "Questo file" if asked["path"] else "Il file in %s" % word if self._is_his(item) else "Il file che si può usare"
        says, at = "%s è di %s: in questo PC non ci sta tutto in memoria, quindi risponderà piano." % (his, choose._gb(item["size"])), ""
        taken = {"large": asked["path"] or choose._place(item)}
        if context:
            says += " Regge al massimo %s token di contesto." % choose._number(context)
            at, taken["context"] = " con %s token di contesto," % choose._number(context), context
        return Ask("context", says, [other, ("Usa %s%s %s" % (word, at, SLOWLY), taken)]) if other else Ask("large", says, [("Sì,%s %s" % (at, SLOWLY), taken)])

    def _how_slow(self) -> None:
        """For the report: a question about a slow file should say how slow it is."""
        self._rule("large", "Quanto sarà lento un modello che non sta tutto in memoria lo so solo dopo averlo misurato.", 26)

    def _his(self) -> str:
        """What he asked, as a sentence begins with it: the file that he named, his quantization, or the file of another one that he took."""
        asked = self.doc["asked"]
        if asked["path"]:
            return "Questo file"
        return "%s di questo modello" % asked["quant"] if asked["quant"] and all(map(self._is_his, self._offered())) else "Il file che avevi scelto"

    def _is_his(self, item: dict) -> bool:
        """Whether the file is in the quantization that he named."""
        quant = self.doc["asked"]["quant"]
        return bool(quant) and choose._word(item["quant"]).upper() == quant.upper()

    def _parts(self, repos: list, item: dict) -> list[str]:
        """Where `fetch` puts the parts of a file of the repositories; FindError for a repository whose name is not that of a folder."""
        entry = next(repo["quants"][item["quant"]] for repo in repos if repo["id"] == item["repo"])
        return [find._local(self.config, item["repo"], part) for part in entry["parts"]]

    def _on_disk(self, repos: list) -> set[str]:
        """The files of the repositories that are here whole, as `choose` calls them (`choose._place`): by their size, `fetch` looks at the rest."""
        here = set()
        for item in choose.files(repos):
            with contextlib.suppress(find.FindError, OSError):
                if sum(map(os.path.getsize, self._parts(repos, item))) == item["size"]:
                    here.add(choose._place(item))
        return here

    def _references(self) -> list[dict]:
        """The files of the original in the order to try them (`choose.reference`), [] when there is none that this machine holds, and when nothing is scored against it (`upgradelarge.taken`)."""
        found = self._found("original")
        if self.doc["original"] is None or upgradelarge.taken(self):
            return []
        try:
            tried, says = choose.reference(found, self.doc["original"], self._on_disk(found["repos"]))
        except choose.Unsettled as why:
            tried, says = [], why.figures
        self.dossier.journal("reference", says)
        return [item for repo, quant in tried for item in choose.files([repo]) if item["quant"] == quant]

    def _room(self) -> int:
        """The free bytes of the disk that the models are on."""
        return shutil.disk_usage(_above(self.config["models_dir"])).free

    def _disks(self) -> dict[int, str]:
        """{the number of a disk: a folder on it} of the disks that hold the models and the lab: one when it holds both."""
        return {os.stat(folder).st_dev: folder for folder in map(_above, (self.config["models_dir"], paths.lab_root()))}

    def _free(self) -> int:
        """The free bytes of those disks."""
        return sum(shutil.disk_usage(folder).free for folder in self._disks().values())

    def _counted(self) -> tuple[list, list]:
        """The files of the model that are counted before any is chosen, whatever room the disk has: (the one that takes the least of it, which is downloaded in any case, alone in a list; those that are downloaded at
        most). Both are empty for a file that he named."""
        asked = self.doc["asked"]
        if asked["path"]:
            return [], []
        if asked["large"]:
            return self._offered(), self._offered()
        here = self._on_disk(self._same())
        _, files, _ = choose.candidates(self._same(), asked["quant"], [1], lambda size, context: True, math.inf, asked["abliterated"], dense=False)
        return [min(self._good([item for item in self._offered() if item["fit"] != "disk"]), key=lambda item: 0 if choose._place(item) in here else item["size"])], files

    def _use(self, *items: dict, files: list | None = None) -> None:
        """Write in `uses` every file that this upgrade has chosen, whoever brought it: the original, the drafter and the files that it has, the `items` that it is about to fetch, and the `files` to compare, which until they
        are chosen are those that were counted. No question offers one of them, of this upgrade or of another (`leftovers.models`)."""
        chosen, repos = [], [*self._found("original")["repos"], *self._found("model")["repos"]]
        for each in (self.doc["reference"], self.doc["drafter"], self.doc["asked"], *self.doc["files"]):
            if each and each["path"]:
                try:
                    chosen += gguf.split_paths(each["path"])
                except gguf.GgufError:  # a part of it is gone
                    chosen.append(each["path"])
        for item in [*items, *(itertools.chain(*self._counted()) if files is None else files)]:
            with contextlib.suppress(find.FindError):  # one that `fetch` refuses for the name of its repository
                chosen += self._parts(repos, item)
        self.doc["uses"] = list(dict.fromkeys(chosen))
        self._write()

    def _limits_of_the_download(self) -> str:
        """What is downloaded at most and what stays free, before anything is; or the question about the disk, when it has no room even for the original and the smallest file. Which files, and at which context, is known once
        the header of the original is here."""
        asked, room, here = self.doc["asked"], self._room(), self._on_disk(self._repos())

        def missing(items: list) -> int:
            return sum({choose._place(item): item["size"] for item in items if choose._place(item) not in here}.values())

        original, (least, files) = self._references()[:1], self._counted()
        files = [*files, *(item for item in upgrademeasure.to_download(self) if choose._place(item) not in map(choose._place, files))]
        self._use(*original)  # before the first question about the disk
        free = max(0, room - hf.FREE_FLOOR_BYTES)
        if missing([*original, *least]) > free:
            self._disk(missing([*original, *least]))
        most = min(missing([*original, *files]), free)
        lines = [*("originale: %s" % choose._of(item) for item in original), *("file: %s" % choose._of(item) for item in files)]
        self.dossier.journal("limits", "\n".join([*lines, "at most %d bytes, %d free now" % (most, room)]))
        for line in lines:
            self.note("  " + line)
        says, version = "Trovato: %s" % (self.doc["model"] or os.path.basename(asked["path"])), self._version()
        if not asked["path"] and ("/" in asked["words"] or set(choose.words(asked["words"])) != set(choose.words(self.doc["original"]))):  # not a name that he wrote
            says += ", di %s%s" % (self.doc["original"].split("/")[0], version and "," + version)
        says += "."
        if most:
            says += " Scarico al massimo %s%s; sul disco restano liberi %s." % (
                choose._gb(most), " (%s sono l'originale, che serve per il confronto)" % choose._gb(missing(original)) if missing(original) else "", choose._gb(room - most))
        else:
            says += " Non c'è niente da scaricare."
        return says if asked["context"] else says + " Quanto contesto regge si sa dopo aver letto %s." % ("il file" if upgradelarge.taken(self) else "l'originale")

    def _good(self, items: list) -> list:
        """Those of `choose.MIN_BITS` or more, all of them when none is."""
        return [item for item in items if re.search(r"\d", item["quant"]) and choose.bits(item["quant"]) >= choose.MIN_BITS] or items

    # ---- the downloads

    def _fetch(self, item: dict) -> str:
        """The first part of a file of the finds, once `fetch` has it on the disk, checked. What was not here before is in `brought`, so that a question can offer to delete what nobody uses: each part with its size and
        its time once it is whole, because a file that is another one by then is his. `_Refused` when `fetch` does not take it, the question about the disk when it has no room for it, UpgradeError when the download
        breaks."""
        which = next(which for which in ("original", "model") if item["repo"] in [repo["id"] for repo in self._found(which)["repos"]])
        try:
            files = self._parts(self._found(which)["repos"], item)
        except find.FindError as error:
            raise _Refused(str(error)) from None
        record, here = next((record for record in self.doc["brought"] if [part["path"] for part in record["files"]] == files), None), [path for path in files if os.path.lexists(path)]
        if not record and not here:
            record = {"repo": item["repo"], "quant": item["quant"], "files": [{"path": path, "bytes": item["size"] if len(files) == 1 else None, "mtime_ns": None} for path in files], "bytes": item["size"]}
            self.doc["brought"].append(record)
        code = None
        try:
            code, text = self._command(["fetch", "--", self.doc["find"][which], item["repo"], item["quant"]])
        finally:  # also when a pause cuts the download
            for part in record["files"] if record else []:
                if (code == 0 or part["path"] not in here) and os.path.isfile(part["path"]):  # `fetch` checked it; when it did not come to its end, what was here before may be a file of his
                    facts = os.stat(part["path"])
                    part.update(bytes=facts.st_size, mtime_ns=facts.st_mtime_ns)
            self._write()
        refused = code and re.search(r"cannot fetch |no longer lists |lists no size for |: HTTP 4(?:01|03|04|10|51) ", text)
        if refused and record and not any(map(os.path.lexists, [*files, *(path + ".part" for path in files)])):
            self.doc["brought"].remove(record)  # nothing of it came
        if refused and "under the floor of" in text:
            self._disk(item["size"])
        if refused:
            raise _Refused(_end(text))
        if code:
            raise UpgradeError("fetch %s %s: exit code %d\n%s" % (item["repo"], item["quant"], code, _end(text)))
        return files[0]

    def _descriptor(self, path: str) -> dict:
        """What the launcher reads in the header of a file; `classify.Rejection` for one that it does not take."""
        if path not in self.headers:
            self.headers[path] = self.app.registry.describe(path)
        return self.headers[path]

    # ---- reference

    def _reference(self) -> str:
        """The original's file. With none, a file of the model stands in for its header: his own, or the largest that the card holds, whose header is read on the site; there is no duel then. One that cannot be had gives way to the next that is what he asked;
        a file that is not is downloaded only after his answer. Before all of it, a model that nobody's engine reads has one written, and its file goes on as one that he named (`upgradearch.write`)."""
        with self._asking():
            written = upgradearch.write(self)
        if written:
            return written
        path = self.doc["asked"]["path"]
        for item in self._references():
            if self._read_first(item):
                return "Originale scaricato"
        if path:
            self._descriptor(path)
            self.doc["reference"] = {"path": path, "original": False}
            if upgradelarge.taken(self):
                self._rule("kl", upgradelarge.NO_DUEL)
                return "L'originale non serve"
            self._rule("kl", "Non c'è un originale con cui confrontare questo file: quanto ha perso nella compressione non è misurato.", 17)
            return "Non c'è un originale da scaricare"
        unread: dict[str, dict] = {}  # of each repository whose architecture no engine here reads, the file that said so
        while files := [item for item in self._usable(self._offered()) if item["repo"] not in unread and (item["fit"] != "disk" or self.doc["asked"]["large"])]:
            item = min(self._good(files), key=lambda item: (("card", "card+ram", "disk").index(item["fit"]), -item["size"]))
            try:
                descriptor = self._on_the_site(item)
            except (find.FindError, classify.Rejection) as why:
                self.dossier.journal("reference", "%s: %s" % (choose._place(item), why))
                self.doc["refused"].append(choose._place(item))
                continue
            if descriptor["media"] or upgradearch.built(self, descriptor):
                return self._stands_in(item)
            unread[item["repo"]] = item
        if unread:  # a release may read it, and then the step `bump` moves an engine: a fork's own architecture gives way to one that a release has
            kinds = {self._on_the_site(item)["arch"]: item for item in reversed(unread.values())}
            return self._stands_in(next((item for arch, item in reversed(kinds.items()) if len(kinds) > 1 and upgradearch.released(self, arch)), next(iter(unread.values()))))
        raise self._none_of_his("%s non si può scaricare." % self._his())

    def _stands_in(self, item: dict) -> str:
        """Have a file of the model, whose header was read on the site, say what the original's would."""
        self.doc["reference"] = {"path": None, "original": False, "repo": item["repo"], "quant": item["quant"]}  # `_files` writes the path of the one that it takes
        if upgradelarge.taken(self):
            self._rule("kl", upgradelarge.NO_DUEL)
            return "L'originale non serve: ho letto com'è fatto il modello"
        self._rule("kl", "Non c'è un originale con cui confrontare i file: installo il più grande che ci sta.", 17)
        return "Non c'è un originale da scaricare: ho letto com'è fatto il modello"

    def _read_first(self, item: dict) -> bool:
        """Whether the original is here and the launcher reads its header: the record's `reference` then. One that cannot be had is left out from then on."""
        self._use(item)
        try:
            path = self._fetch(item)
            self._descriptor(path)
        except (_Refused, classify.Rejection) as why:
            self.dossier.journal("reference", "%s: %s" % (choose._place(item), why))
            self.doc["refused"].append(choose._place(item))
            return False
        self.doc["reference"] = {"path": path, "original": True}
        return True

    def _on_the_site(self, item: dict) -> dict:
        """The descriptor of a file of the model that is not here, from its header on the site (`find.descriptor`), with the path that `fetch` would give it: what is looked for beside a file is looked for there. FindError
        and `classify.Rejection` for one that is of no use; UpgradeError when the site does not answer."""
        name = "%s %s" % (item["repo"], item["quant"])
        if name not in self.headers:
            repo = next(repo for repo in self._same() if repo["id"] == item["repo"])
            path = self._parts([repo], item)[0]
            try:
                self.headers[name] = {**find.descriptor(repo, item["quant"], hf.BASE_URL), "path": path}
            except hf.HfError as error:
                raise UpgradeError("fetch %s: %s" % (name, error)) from None
        return self.headers[name]

    def _look_for_a_fork(self, item: dict) -> None:
        """Raise `_Refused`, before a file of the model that is not here is downloaded, when its header has another architecture than the model and no engine here reads it: it was made for the program of a fork."""
        try:
            if any(map(os.path.lexists, self._parts(self._same(), item))):
                return
            descriptor = self._on_the_site(item)
        except find.FindError as error:
            raise _Refused(str(error)) from None
        if descriptor["arch"] != self._model()["arch"] and not descriptor["media"] and not upgradearch.built(self, descriptor):
            raise _Refused("no engine reads its architecture, %s; the model's is %s" % (descriptor["arch"], self._model()["arch"]))

    def _model(self) -> dict:
        """The descriptor of the file that says what the model is, `reference` of the record."""
        known = self.doc["reference"]
        return self._descriptor(known["path"]) if known["path"] else self._on_the_site(known)

    # ---- the engine

    def _bump(self) -> str:
        """An engine that reads the architecture. Its row of the launcher's matrix says so (`supported`); when none does and every llama.cpp build refuses it for its architecture alone, a newer llama.cpp can."""
        record, state = self.doc["bump"], self._bump_state()
        if record and record["undo"] and state != "undone":  # the runner was killed before the engine was back
            self._give_back(record)
        if state == "undoing":  # what the launcher has now is about to go
            raise Waits("bump", "Aspetto che il motore di prima sia di nuovo al suo posto.")
        if state == "undone":
            record["left"] = None  # the lines name the engine of now again
        aged = self.doc["aged"]
        old = aged and aged["repeats"] and trees.pin(BUMP_FAMILY) == aged["pin"]  # the engine reads the model, and is no good for it
        # the engine reads the model by now, and the adoption is still to be finished; or a newer release was begun, whatever reads the model
        half = record and not record["commit"] and not aged and (state in ("adopting", "adopted") or record["newer"] and state != "undone")
        if old or half or not self._read_by_an_engine():
            if state == "undone" and not aged:  # `bump adopt` refuses it for ever, and a new one would bring the same release
                if record["undo"]:  # this upgrade took it back, and was killed before it could say so
                    self._ages("engine", record["undo"]["says"])
                self._ages("bump", "Aspetto una versione migliore del motore: quella che sa leggere questo modello è stata tolta a mano.")
            if aged:
                if not upgradeengines.released(aged, self.dossier.printed):
                    raise Waits(aged["what"], aged["says"], 24)
                self._new_bump(None)
            self._move_the_engine(self._model()["arch"])
            if not self._read_by_an_engine():
                raise Waits("engine", "Aspetto che esca un motore che sappia farlo funzionare.")
        self.doc["aged"] = None
        if self.doc["asked"]["official"]:
            upgradearch.judge(self)
        return "Un motore sa farlo funzionare"

    def _ages(self, what: str, says: str) -> NoReturn:
        """Wait for a release that may be better than that of the bump of this upgrade, which failed (`upgradeengines.released` says when)."""
        data = bumpfile.load(self.doc["bump"]["id"])
        self.doc["aged"] = {"pin": data["pin_to"], "date": data["date"], "what": what, "says": says, "repeats": False}
        raise Waits(what, says, 24)

    def _give_back(self, record: dict) -> NoReturn:
        """Take the adoption of the bump back, for the reason that `undo` of its record says."""
        self._write()  # before the command: a runner that is killed goes on with it
        self._done(["bump", "undo", "--why=overgear upgrade %s: %s" % (self.doc["id"], record["undo"]["why"]), "--", record["id"]])
        record.update(left=None, commit=None)
        self._ages("engine", record["undo"]["says"])

    def _bump_state(self) -> str | None:
        """The state of the bump of this upgrade, None when it has none and when its record cannot be read."""
        with contextlib.suppress(bumpfile.BumpError):
            return self.doc["bump"] and bumpfile.load(self.doc["bump"]["id"])["state"]

    def _read_by_an_engine(self) -> bool:
        """Whether an engine that is built reads the model, once those that are missing were built; False when none does, and a newer llama.cpp is what it takes. `Waits` for one that reads it and could not be built. A model
        that draws is no work for any of them, and he is told so."""
        descriptor = self._model()
        if descriptor["media"]:
            raise Ask("name", "Questo modello fa immagini o video: qui si aggiungono solo quelli che scrivono.")
        remedies.build_the_missing(self, self._rows(descriptor))
        rows, built = self._rows(descriptor), self.app.builds()
        # a llama.cpp that is not built has no list of what it reads, and its row says nothing against it
        suited = [name for name, row in rows.items() if row["supported"] and (built[name] or phases._architecture_gate(row) or name not in trees.LLAMA_ENGINES)]
        if suited and not any(built[name] for name in suited):
            remedies.forget(self, "engine")
            raise Waits("engine", "Aspetto che sia di nuovo installato il motore che sa farlo funzionare.", 8)
        return bool(suited)

    def _rows(self, descriptor: dict, context: int | None = None) -> dict:
        """The rows of the launcher's matrix for a model, those of the engines that write."""
        return phases._language_rows(self.app.decide(descriptor, self.app.decision_hardware(), context))

    def _on_the_engine(self) -> tuple[list, list]:
        """The registered models that start on an engine of `BUMP_FAMILY`: those that he uses, the brain and the one that the chat has now, and the others. With no model for the chat loaded (a measurement stops it, and a
        clip takes its place) each of them can be the chat's, and there are no others."""
        installed = self.app.registry.list()
        loaded = launcher.ready_model(launcher.launcher_url(self.config), self.config.get("api_key"))
        chat = next((entry["id"] for entry in installed if entry["id"] == loaded and not (entry.get("descriptor") or {}).get("media")), None)
        found = []
        for entry in installed:
            with contextlib.suppress(scout.ScoutError):  # one that the launcher would not start is on no engine
                if scout.engine_family(scout.installed_start(self.config, entry["id"])["engine"]) == BUMP_FAMILY:
                    found.append(entry["id"])
        used = [name for name in found if chat is None or name in (chat, firemine_config.brain(self.config))]
        return used, [name for name in found if name not in used]

    def _new_bump(self, arch: str | None) -> dict:
        """The bump of `BUMP_FAMILY` to the oldest release that reads `arch`, or to the newest (None) in place of one that failed, as the record keeps it. One model is measured in full although he does not use it when those
        that he uses are on other engines; none when no model is on this one."""
        used, others = self._on_the_engine()
        if not used:
            used, others = others[:1], others[1:]
        remedies.keep_the_changes(self)
        code, text = self._command(["bump", "new", *(["--for-arch=" + arch] if arch else []), "--", BUMP_FAMILY])
        if code and re.search(r"no tag (after|of) ", text):
            raise Waits("engine", "Aspetto che esca un motore che sappia farlo funzionare.")
        made = re.search(r"^bump (p[0-9]+) made: ", text, re.MULTILINE)
        if not made:
            raise UpgradeError("bump new: exit code %d\n%s" % (code, _end(text)))
        self.doc["bump"] = {"id": made.group(1), "measured": used, "unmeasured": others, "refused": [], "left": None, "commit": None,
                            "newer": arch is None, "breaks": 0, "worked": [], "undo": None}
        self.doc["aged"] = None
        self._write()
        return self.doc["bump"]

    def _move_the_engine(self, arch: str) -> None:
        """Move `BUMP_FAMILY` to the release: `bump new`, `run`, `adopt` and `commit`, each taken up where it was. The models that he uses are measured in full on the new release and must lose nothing; any other one is tried
        once, after the adoption, and the record says that it was not measured."""
        record = self.doc["bump"] or self._new_bump(arch)
        if not record["refused"]:
            self._measure_the_engine(record)
        if record["refused"]:
            self._ages("bump", "Aspetto una versione migliore del motore: quella che sa leggere questo modello non ha superato le prove con i modelli che usi.")
        if self._bump_state() not in ("adopting", "adopted"):  # what one that was cut has changed is its own
            remedies.keep_the_changes(self)  # again: the measurements took hours
        self.watch.look()  # a pause that comes before this installs nothing
        with self.watch.uncut():
            try:
                self._install_the_engine(record)
            finally:
                self._child(None)
        data = bumpfile.load(record["id"])
        record.update(left=len(data["adopt"]["mentions"]) + len(data["adopt"]["reread"]), commit=data["adopt"]["commit"])
        self._rule("bump", "Ho portato un motore alla versione %s, %s. Restano %d righe di testo da aggiornare a mano." % (
            data["ref"], "la più nuova" if record["newer"] else "la prima che sa leggere questo modello", record["left"]))

    def _install_the_engine(self, record: dict) -> None:
        """Adopt the bump, try on it the models that were not measured, and commit. It is one installation, because until the commit what the adoption changed lies in the user's repository: a pause waits for all of it.
        While the models are tried no command runs, and the `child` of the record is this process, as if it were the commit: whoever stops everything sees that it installs."""
        if record["unmeasured"]:
            from overgear import brain  # here: only a bump with such a model needs it, and before anything is moved
        if bumpfile.load(record["id"])["state"] != "adopted":
            self._adopt_the_engine(record)
        self._child(["bump", "commit", "--", record["id"]], os.getpid(), gate.start_ticks(os.getpid()))
        for name in record["unmeasured"]:
            self.dossier.journal("works-check", name)
            check = brain.works_check(name, self.config, self.dossier.dir, note=self.dossier.printed)
            self.dossier.printed(str(check))
            self._rule("bump", "Sul motore nuovo non ho misurato %s: l'ho provato e %s." % (choose.model_of(self.app.registry.get(name)["path"]) or name, "risponde" if check["passed"] else "non risponde come deve"),
                       None if check["passed"] else 24)
            if not check["passed"] and name in record["worked"]:
                record["undo"] = {"why": "%s passed its works check before, and fails it now" % name,
                                  "says": "Aspetto un motore più nuovo: con %s %s non funziona più." % (bumpfile.load(record["id"])["ref"], choose.model_of(self.app.registry.get(name)["path"]) or name)}
                self._give_back(record)
        if not bumpfile.load(record["id"])["adopt"]["commit"]:
            self._done(["bump", "commit", "--", record["id"]])

    def _adopt_the_engine(self, record: dict) -> None:
        """`bump adopt`. One that stops half way for the second time is taken back: the release cannot be installed here. What is in the way of it (another measurement, a power-off, a card that does not answer) says
        nothing of the release."""
        if record["unmeasured"] and self._bump_state() != "adopting":  # before the engine changes under them
            from overgear import brain

            passed = brain.passed(self.config)
            record["worked"] = [name for name in record["unmeasured"] if name in passed]
            self._write()
        try:
            self._done(["bump", "adopt", "--", record["id"]])
        except UpgradeError as error:
            if self._bump_state() == "adopting" and WENT_OFF not in str(error) and not remedies.in_the_way(str(error)) and not missing_limits() and not upgradeengines.stuck(str(error), self.config):
                record["breaks"] += 1
                if record["breaks"] >= upgradeengines.ADOPT_BREAKS:
                    self.dossier.journal("bump", str(error))
                    record["undo"] = {"why": "its adoption stopped half way %d times" % record["breaks"],
                                      "says": "Aspetto un motore più nuovo: la versione %s non si riesce a installare." % bumpfile.load(record["id"])["ref"]}
                    self._give_back(record)
            raise

    def _measure_the_engine(self, record: dict) -> None:
        """Run the bump until it can be adopted: its patches replayed, the models that he uses measured on the new release. One that was measured and is not good for them gets the reasons in `refused`, and is never measured
        again: the same release would hold the card for hours to say the same. `Waits` for one whose run stopped `BUMP_RUNS` times."""
        dossier = bumpfinal._Dossier(record["id"])
        for _ in range(BUMP_RUNS):
            data = bumpfile.load(record["id"])
            if data["state"] not in bumpfile.REPLAY_STATES or not bumpjudge.adoptable(data):
                break
            job_id = self._running(dossier)
            if job_id is None:
                _need_the_limits()
                self._done(["bump", "run", *("--model=" + name for name in record["measured"]), "--driver=local", "--", record["id"]])
                job_id = _jobs(dossier)[-1]
            if self._job(dossier, job_id, stopped=batch.STOPPED_CODE) == 0:
                break
        else:
            if upgradeengines.stuck("", self.config):  # the batch of the bump stopped for it, each time
                raise Waits("card", upgradeengines.CARD)
            raise Waits("bump", "Aspetto di poter finire le prove del motore nuovo.")
        data = bumpfile.load(record["id"])
        record["refused"] = bumpjudge.adoptable(data) if data["state"] in bumpfile.REPLAY_STATES else [data["why"] or "it failed"] if data["state"] == "failed" else []
        if record["refused"]:
            self.dossier.journal("bump", "%s is not adopted: %s" % (record["id"], "; ".join(record["refused"])))

    # ---- drafter

    def _drafter(self) -> str:
        self.doc["drafter"] = None  # this step is made again when he took a drafter away
        descriptor = self._model()
        if descriptor["mtp"]:
            return "Sa già scrivere in fretta da solo"
        there, problem = dflash2.find(descriptor, self.config["models_dir"])
        if there:
            self.doc["drafter"] = {"path": there["path"]}
            self._use()
            return "Il file che lo fa scrivere più in fretta c'è già"
        if isinstance(problem, dflash2.Ambiguous):  # an engine that drafts with one of them would not start (`_fits`)
            return "C'è più di un file che lo fa scrivere più in fretta: non ne aggiungo"
        item, says = choose.drafter(choose.files(self._repos()))
        self.dossier.journal("drafter", says)
        if item is None:
            return "Nessuno ha pubblicato un file che lo faccia scrivere più in fretta"
        self._use(item)
        try:
            self._fetch(item)
        except _Refused as why:
            self.dossier.journal("drafter", str(why))
        there, problem = dflash2.find(descriptor, self.config["models_dir"])
        if not there:
            self.dossier.journal("drafter", problem)
            return "Il file che lo farebbe scrivere più in fretta non va bene per questo modello: ne fa a meno"
        self.doc["drafter"] = {"path": there["path"]}
        return "Ho il file che lo fa scrivere più in fretta"

    # ---- the memory, and the search for more speed

    def _memory(self) -> str:
        return upgrademeasure.memory(self)

    def _improve(self) -> str:
        return upgrademeasure.search(self)

    # ---- what fits

    def _look_at_the_machine(self) -> None:
        """Read the machine as a start of the launcher finds it, and what its card leaves to an engine: what the launcher itself subtracts for the driver and for the desktop."""
        self.reading = self.app.decision_hardware()
        costs = matrix.constants(self.config.get("cost"))
        machine = matrix.Context(self.reading, {}, costs, self.config["gpu"])
        self.card = (machine.vram_bytes or 0) - (costs["vram_runtime_reserve_mib"] + machine.desktop_reserve_mib()) * matrix.MIB

    def _fits(self, descriptor: dict, context: int, slow: bool = False) -> bool:
        """Whether a language engine of this machine starts the model at `context` by the launcher's own count and answers from its memory. The launcher takes the context of a dense model as it is asked, so what its row
        says that the engine would hold of the card is looked at too, but for a row that is made of what starts measured, which holds the context itself to that. Once the memory was measured for this upgrade, the formula says
        nothing of the other engines of llama.cpp. With `slow` also an engine that reads the weights from the disk while it answers, or keeps layers of a dense model in the RAM. When the only engines
        that would are those that the launcher does not start because two drafters of the model are in one place (`dflash2.Ambiguous`), the question which of them goes, or the wait for it when none of them may."""
        doubled, measured = None, upgrademeasure.figures(self)
        for name, row in phases._language_rows(self.app.decide(descriptor, self.reading, context, measured=measured)).items():
            if measured and name in trees.LLAMA_ENGINES and name not in measured:
                continue
            counted, on_host = row.get("engine_vram"), row["config"].get("gpu_layers") is not None
            warned = {warning["code"]: warning["message"] for warning in row["warnings"]}
            if (row["runnable"] and (row["config"].get("max_context") or context) >= context and (on_host or counted is None or counted.get("from") == "measured" or counted["vram_bytes"] <= self.card)
                    and (slow or not on_host and not FROM_THE_DISK & warned.keys())):
                if "drafter_unavailable" not in warned:
                    return True
                doubled = warned["drafter_unavailable"]
        if doubled:
            self.dossier.journal("drafter", doubled)
            files = re.split(r", (?=/)", doubled.rpartition("keep one of ")[2])
            raise self._ask_which(files) or Waits("drafter", "Aspetto che di questi file, che fanno la stessa cosa, ne resti uno solo: %s." % choose._and(list(map(_short_path, files))), again="drafter")
        return False

    def _ask_which(self, among: list) -> Ask | None:
        """The question which of the drafters `among`, of which an engine takes one alone, goes: whoever brought them, the largest first (`choose.drafter` takes the smallest), each answer the file that stands in its
        place. None when somebody uses every one of them: the one that this upgrade or a registered model drafts with is not offered."""
        there = [path for path in among if os.path.isfile(path)]
        items = leftovers.models([{"path": path, "bytes": os.stat(path).st_size, "mtime_ns": os.stat(path).st_mtime_ns} for path in there], self.config)
        items = sorted(items, key=lambda item: -item["bytes"])[:MAX_DRAFTERS]
        if not items:
            return None
        return Ask("drafter", "Il motore accetta un solo file di questo tipo, e qui ce ne sono %d: quale tolgo?" % len(there),
                   [("%s%s (%s)" % (DELETES, _short_path(item["path"]), choose._gb(item["bytes"])), {}) for item in items], again="drafter", among=among, **_covers(items))

    def _longest(self, descriptor: dict, context: int, slow: bool = False) -> int:
        """The longest context that the model fits at (`_fits`, which has `slow`): `context` itself, or a shorter one to `CONTEXT_STEP`; 0 when it fits at none."""
        if self._fits(descriptor, context, slow):
            return context
        low, high = 0, (context - 1) // CONTEXT_STEP
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if self._fits(descriptor, middle * CONTEXT_STEP, slow) else (low, middle - 1)
        return low * CONTEXT_STEP

    # ---- files

    def _files(self) -> str:
        """The context and the files. Before he is asked about a model that fits nowhere, or that waits for a smaller file, its memory is measured: the formula may count too much."""
        try:
            return self._pick()
        except (Ask, Waits) as why:
            if why.what not in ("context", "large") or not upgrademeasure.look_again(self):
                raise
        return self._pick()

    def _pick(self) -> str:
        asked, reference, scored = self.doc["asked"], self.doc["reference"], self._judge() is not None
        self._look_at_the_machine()
        original = self._model()
        contexts = choose.contexts(original["params"]["max_position_embeddings"], asked["context"])
        contexts = upgrademeasure.contexts(self, contexts)
        context, files = self._his_file(contexts) if asked["path"] else self._chosen(original, contexts, scored)
        if reference["original"] and not scored:
            self._rule("kl", "Nessun programma di questo PC sa confrontare questo modello con il suo originale: installo il file più grande che ci sta.", 21)
        if context < contexts[0]:
            self._rule("context", "%s: il contesto è di %s." % (self._not_at(contexts[0], "Nessun file di buona qualità"), choose._number(context)))
        if not (asked["path"] or asked["quant"] or asked["large"]) and choose.bits(files[0]["quant"]) < choose.MIN_BITS:
            self._rule("quant", "Di questo modello ci stanno solo file molto compressi: può sbagliare più dell'originale.")
        self.doc.update(context=context, files=[{"label": label, "path": item["path"], "quant": item["quant"] if asked["path"] else choose._word(item["quant"]), "size": item["size"]}
                                                for label, item in zip(find._labels(files), files)])
        if not reference["original"]:
            self.doc["reference"] = {"path": files[0]["path"], "original": False}
        self._use(files=[] if asked["path"] else files)
        return "Contesto di %s token. File: %s" % (choose._number(context), choose._and(["%s (%s)" % (entry["label"], choose._gb(entry["size"])) for entry in self.doc["files"]]))

    def _his_file(self, contexts: list) -> tuple[int, list]:
        """The context for the file that he named."""
        asked = self.doc["asked"]
        path, descriptor = asked["path"], self._descriptor(asked["path"])
        item = {"repo": "", "quant": _own_quant(path), "size": descriptor["bytes"]["files"], "path": path}
        context = next((context for context in contexts if self._fits(descriptor, context, slow=bool(asked["large"]))), None)
        if context is None:
            raise self._nothing_fits([item], lambda item: descriptor, contexts)
        return context, [item]

    def _chosen(self, original: dict, contexts: list, scored: bool, without: list | None = None) -> tuple[int, list]:
        """The context and the files to compare, on the disk; one file, the largest, when nothing scores them, and the one that he took although it is slow. A file is chosen by its size, as if it were the original made
        smaller, and kept when its own header fits too: when none of them does, the choice is made again with what their headers say. `without` (`choose._place`) are files that another
        one is looked for in place of: `choose.Unsettled` then, and no question, when there is none."""
        asked, repos = self.doc["asked"], self._same()
        own = {}  # the headers of the files that are here, by the size of the file: it is all that `choose.candidates` says of one
        gone = self.doc["refused"]  # what cannot be had is left out after his answer too: of two such files each would bring back the question about the other, for ever

        def by_size(size: int) -> dict:
            return own.get(size) or choose.scaled(original, size)

        def of(item: dict) -> dict:
            return by_size(item["size"])

        def choice(quant: str | None, room: float) -> tuple[int, list, str]:
            left = [{**repo, "quants": {key: entry for key, entry in repo["quants"].items() if "%s/%s" % (repo["id"], entry["parts"][0]) not in (*gone, *(without or ()))}} for repo in repos]
            return choose.candidates(left, quant, contexts, lambda size, context: self._fits(by_size(size), context), room, asked["abliterated"], dense=not original["moe"], on_disk=self._on_disk(repos))

        def had(item: dict) -> str | None:
            """The path of a file, on the disk and with a header that the launcher takes, which is what it is judged by from then on; None for one that cannot be had, which is left out."""
            try:
                self._look_for_a_fork(item)
                path = self._fetch(item)
                own[item["size"]] = self._descriptor(path)
                return path
            except (_Refused, classify.Rejection) as refused:
                gone.append(choose._place(item))
                self.dossier.journal("files", "without %s: %s" % (choose._place(item), refused))
                return None

        def other(shorter: bool, slow: bool = False) -> tuple[str, dict] | None:
            """The answer that takes a file which he did not ask for: the one that the rules choose or, with `shorter`, the one that holds the longest context when none holds one that they try, and with `slow` the one that
            runs at the longest when none stays in the memory. None when there is none."""
            with contextlib.suppress(choose.Unsettled):
                return self._other(choice(None, math.inf)[1][0])
            context, item = self._held(self._usable(self._published()), of, contexts[-1], slow) if shorter else (0, None)
            return self._other(item, context if context < contexts[-1] else None, slow) if item else None

        def slow_context(item: dict) -> int:
            context = next((context for context in contexts if self._fits(of(item), context, slow=True)), None)
            if context is None:
                raise self._nothing_fits([item], of, contexts, other)
            return context

        if asked["large"]:
            item = self._offered()[0]
            slow_context(item)  # by its size: one that no engine starts is not downloaded
            self._use(files=[item])
            path = had(item)
            if not path:
                raise self._nothing_fits([], of, contexts, other)
            return slow_context(item), [{**item, "path": path}]
        while True:
            try:
                context, taken, says = choice(asked["quant"], self._room())
            except choose.Unsettled as why:
                self.dossier.journal("files", why.figures)
                if why.question == "disk":
                    wanted = choice(asked["quant"], math.inf)[1]
                    self._use(files=wanted)
                    self._disk(wanted[0]["size"])  # the largest: of the files that fit, the last that the choice gives up
                if without is not None:
                    raise
                raise self._nothing_fits(self._usable(self._offered()), of, contexts, other) from None
            self.dossier.journal("files", says)
            self._use(files=taken)
            good = []
            for item in taken if scored else taken[:1]:
                path = had(item)
                if path and self._fits(self._descriptor(path), context):
                    good.append({**item, "path": path})
                elif path:
                    self.dossier.journal("files", "%s: its own header does not fit at %d tokens" % (choose._place(item), context))
            if good:
                return context, good

    def _held(self, items: list, of: Callable[[dict], dict], context: int, slow: bool = False) -> tuple[int, dict | None]:
        """(the longest context up to `context` that one of the files holds in the memory, or runs at with `slow`, that file), of `choose.MIN_BITS` or more when one of those holds any, the smallest of two that hold the same;
        (0, None) when none does."""
        for some in (self._good(items), items):
            longest, item = max(((self._longest(of(item), context, slow), item) for item in some), key=lambda held: (held[0], -held[1]["size"]), default=(0, None))
            if longest:
                return longest, item
        return 0, None

    def _nothing_fits(self, items: list, of: Callable[[dict], dict], contexts: list, other: Callable[..., tuple | None] = lambda shorter, slow=False: None) -> Exception:
        """What to raise when none of `items` (`of` is the descriptor of one; there is none when none can be downloaded) holds a context that was tried: in the memory or, after his yes to a slow file, at all. The question
        `context`, with the longest that one of them does hold and with the answer `other` of a file that he did not ask for; the question about a slow file (`_slow`) when they run, but not from the memory, with the longest
        context that it runs at; when they run at none, the file that he did not ask for alone, a slow one when no other is left; and when there is none, the wait for one."""
        asked, last, accepted = self.doc["asked"], contexts[-1], bool(self.doc["asked"]["large"])
        longest, _ = self._held(items, of, last, slow=accepted)
        if longest:
            says = "%s non può funzionare in questo PC con %s token di contesto, nemmeno piano." % (self._his(), choose._number(last)) if accepted else self._not_at(last, "Nessun file di questo modello") + "."
            return Ask("context", says, [("Usa %s token di contesto" % choose._number(longest), {"context": longest}), *filter(None, [other(accepted)])])
        instead = other(True)
        longest, slow = self._held(items, of, last, slow=True)
        if slow:
            return self._slow(slow, instead, longest if longest < last else None)
        instead = instead or other(True, slow=True)
        if instead:
            return Ask("context", self._his() + (" non può funzionare in questo PC, nemmeno piano." if items else " non si può scaricare."), [instead])
        if asked["path"]:
            return Ask("context", "Questo file non ci sta in questo PC, a nessun contesto.")
        return Waits("context", NO_FILE, again="find")

    def _not_at(self, context: int, every: str) -> str:
        """That his file, or his quantization, does not fit at `context`; `every` does not when he named neither."""
        asked = self.doc["asked"]
        his = "Questo file" if asked["path"] or asked["large"] else asked["quant"]
        return "%s ci sta con %s token di contesto" % (his + " non" if his else every, choose._number(context))

    # ---- the disk

    def _lacks(self, needed: int) -> int:
        """How many bytes the disk lacks for `needed` more beside the floor of `fetch`, to a tenth of a GB as it is said: freeing what he reads is enough. 0 or less when they are there."""
        return math.ceil((needed + hf.FREE_FLOOR_BYTES - self._room()) / 1e8) * 10**8

    def _disk(self, needed: int) -> None:
        """Raise the question about the disk that has no room for `needed` bytes more, or the wait for the room when nothing that nobody uses would make it."""
        lacks = self._lacks(needed)
        if lacks <= 0:
            raise UpgradeError("the disk had no room for %d bytes a moment ago, and has it now" % needed)
        raise self._ask_for_room(needed) or Waits("disk", "Aspetto che si liberino %s sul disco." % choose._gb(lacks))

    def _ask_for_room(self, needed: int) -> Ask | None:
        """The question that makes room for `needed` bytes more: to delete what upgrades that have ended brought and nobody uses, the largest download first, and then the builds that nobody uses, as many as it takes by what
        they are sure to give back. None when all of it is not enough."""
        lacks, items = self._lacks(needed), []
        for found in self._what_nobody_uses():
            items += found
            if leftovers.frees(items) >= lacks:
                break
        else:
            return None
        return Ask("disk", "Mancano %s per scaricare il modello." % choose._gb(lacks), [("%s%s (%s)" % (DELETES, _these(items), choose._gb(leftovers.frees(items))), {}), ("Ho fatto spazio io: riprova", {})],
                   needed=needed, **_covers(items))

    def _what_nobody_uses(self) -> Iterator[list[dict]]:
        """What a question about the disk may offer, in its order: each download of an upgrade that has ended, then each build, the largest first. The builds are looked for only when somebody asks for the first of them:
        every file of theirs is measured. When the lab is on another disk than the models they make no room for one."""
        downloads = []
        for other in _every():
            with contextlib.suppress(UpgradeError):  # of a record that cannot be read nobody knows what it uses: `leftovers.models` lets nothing go then
                doc = other.read()
                downloads += [record["files"] for record in doc["brought"] if doc["state"] in leftovers.ENDED]
        free = {item["path"].removesuffix(".part"): item for item in leftovers.models([file for files in downloads for file in files], self.config)}
        found = [[free.pop(file["path"]) for file in files if file["path"] in free] for files in downloads]
        yield from sorted(found, key=lambda items: -_bytes(items))
        for item in sorted(leftovers.builds(time.time()) if len(self._disks()) == 1 else [], key=lambda item: -item["bytes"]):
            yield [item]

    # ---- the duel

    def _judge(self) -> str | None:
        """The llama.cpp engine whose tools score the files against the original; None when there is no original, and when no build of llama.cpp reads the model."""
        if not self.doc["reference"]["original"]:
            return None
        arch = self._descriptor(self.doc["reference"]["path"])["arch"]
        engine = (duel.engine_option(self.config, arch).split() or [duel.DEFAULT_ENGINE])[-1]
        listed = duel.architectures_of(self.config, engine)
        return engine if listed is None or arch in listed else None

    def _tool(self) -> str:
        engine = self._judge()
        if engine is None:
            return "Non c'è un confronto da fare"
        try:
            numerics.check_tool(engine)
        except numerics.NumericsError as why:
            self.dossier.journal("tool", str(why))
            self._done(shlex.split(numerics._commands(engine)[1]), script=True)
            numerics.check_tool(engine)
        return "Tutto pronto per il confronto"

    def _duel(self) -> str:
        """The files in the order to install them. A file that is no copy of the original (`duel._same_model`: another tokenizer, another number of layers) cannot be scored and goes last."""
        engine, files = self._judge(), self.doc["files"]
        scored, others = self._copies(files) if engine else ([], files)
        if not scored:
            return "File scelto: %s, senza confronto" % self._said(files[0])
        name = self._played(engine, scored)
        found = _read(os.path.join(duel.duel_root(), name, duel.DUEL_FILE))
        try:
            order, says = choose.file_of(found, dict.fromkeys(found["candidates"], True))  # the step `files` asked their headers
        except choose.Unsettled as why:
            order, says = sorted(found["candidates"], key=lambda label: -found["candidates"][label]["size"]), why.figures
            self._rule("kl", "Il confronto non ha potuto giudicare le risposte di questo modello: installo il file più grande che ci sta.", 17)
        self.dossier.journal("duel", says)
        labels = {entry["label"]: entry for entry in scored}
        self.doc.update(duel=name, files=[*(labels[label] for label in order), *others])
        return "File scelto: %s" % self._said(self.doc["files"][0])

    def _said(self, entry: dict) -> str:
        return "%s (%s)" % (entry["label"], choose._gb(entry["size"]))

    def _copies(self, files: list) -> tuple[list, list]:
        """(the files that are copies of the original, the others)."""
        original, copies, others = duel._model("reference", self.doc["reference"]["path"]), [], []
        for entry in files:
            try:
                duel._same_model(entry["label"], duel._model(entry["label"], entry["path"]), original)
                copies.append(entry)
            except duel.DuelError as why:
                self.dossier.journal("duel", str(why))
                self._rule("kl", "%s non è una copia dell'originale e non si può confrontare: lo provo per ultimo." % entry["label"])
                others.append(entry)
        return copies, others

    def _played(self, engine: str, files: list) -> str:
        """The name of the duel of these files, played to its end: planned when it is not, waited for when its job runs, else gone on with from its own files."""
        reference, candidates = self.doc["reference"]["path"], {entry["label"]: entry["path"] for entry in files}
        for number in itertools.count(1):  # the files of an earlier choice of this upgrade can have a duel of that name
            name = self._name() + ("-%d" % number if number > 1 else "")
            directory = os.path.join(duel.duel_root(), name)
            plan = _read(os.path.join(directory, duel.PLAN_FILE))
            if plan is None or plan["reference"]["path"] == reference and {entry["label"]: entry["path"] for entry in plan["candidates"]} == candidates:
                break
        dossier = duel.Duel(directory, name, reference)
        if plan is None:
            _need_the_limits()
            self._done(["duel", "--reference=" + reference, *("--candidate=%s=%s" % each for each in candidates.items()), *(["--engine=" + engine] if engine != duel.DEFAULT_ENGINE else []), "--", name])
            self._job(dossier, _jobs(dossier)[-1])
        elif not os.path.isfile(os.path.join(directory, duel.DUEL_FILE)):
            running = self._running(dossier)
            if running:
                self._job(dossier, running)
            else:
                _need_the_limits()
                self._done(["duel-run", "--", name])
        return name

    # ---- campaign

    def _campaign(self) -> str:
        """The campaign of the first file, made with the command `new`, which looks for open clues; those of the launcher's count of the memory are measured first, which can settle them. One of the same file that was there is his and is left alone."""
        entry = self.doc["files"][0]
        upgrademeasure.hand_over(self, entry["path"])
        if not self.doc["slug"]:
            self.doc["slug"] = self._free_slug(entry["path"])
            self.doc["campaigns"].append(self.doc["slug"])
            self._write()  # before the campaign is made: one of this name that is there later is this upgrade's
        if os.path.isdir(os.path.join(paths.campaign_root(), self.doc["slug"])):
            return "Misure pronte a partire"
        said = "overgear upgrade %s passes it by a written rule and names it in its report: not the user's words" % self.doc["id"]
        arch = gguf.read_architecture(entry["path"])
        met = [clue for clue in clues.open_clues(clues.register_path(), blocking_only=True) if clues.stops(clue) in (clues.EVERY, arch)]
        met = upgrademeasure.settle_clues(self, met)
        # `new` reads the register again: it refuses for a clue that opened or closed since, and the step that failed looks once more
        self._done(["new", "--quant=" + entry["quant"], "--context=%d" % self.doc["context"], "--slug=" + self.doc["slug"],
                    *(word for clue in met for word in ("--despite", clue["id"], said)), "--", entry["path"]])
        for clue in met:
            self._rule("clues", clue["italian"])
        return "Misure pronte a partire"

    def _free_slug(self, path: str) -> str:
        slug = campaign.slug_from_path(path)
        own = "%s-%s" % (slug, self.doc["id"])
        names = itertools.chain((slug, own), ("%s-%d" % (own, number) for number in itertools.count(2)))
        return next(name for name in names if name not in campaign.RESERVED_SLUGS and not os.path.exists(os.path.join(paths.campaign_root(), name)))

    # ---- the phases of the campaign

    def _opened(self) -> campaign.Campaign:
        return campaign.Campaign.open(paths.campaign_root(), self.doc["slug"])

    def _phase(self, name: str) -> None:
        """Take the campaign one command further in its phase `name`, and say what came of the phase when that closed it. One command at a time: the second try of `_make`, its question and its wait for another measurement are
        of that one."""
        made = self._opened()
        if made.phase_status(name) in OPEN:
            if name != "intake":  # it reads the file, and no more
                _need_the_limits()
            try:
                self._go_on(made)
            except choose.Unsettled as why:
                if upgradeengines.stuck(why.figures, self.config):
                    raise Waits("card", upgradeengines.CARD) from None
                if name != "baseline" or not self._without_end(made):
                    self._unsettled(name, why)
        if self.doc["slug"] and made.phase_status(name) not in OPEN:
            says, decided = self._told(made, name)
            for rule in decided:
                self._rule(*rule)
            self._say(name, "done", says)

    def _told(self, made: campaign.Campaign, name: str) -> tuple[str, list]:
        """`settle.told`. The phase is closed by then, and what is said of it stops nothing: words that cannot be made of its files are in the journal, and he reads that it is done."""
        try:
            return settle.told(made, self.config, self.doc, name)
        except Exception:
            self.dossier.journal("error", "%s\n%s" % (name, traceback.format_exc()))
            return "Fatto", []

    def _go_on(self, made: campaign.Campaign) -> None:
        """Wait for the job of the campaign that runs, which a driver or a killed runner may have left there, or do what the rules say is next."""
        job_id = made.running_job()
        if job_id:
            return self._ended(made, job_id)
        try:
            argv = settle.settle(made, self.config, self.doc)
        except settle.NextFile as why:
            return remedies.REMEDIES["refusals"](self, made, why)
        except settle.Unread as why:
            return self._newer_engine(made, why)
        if argv == self.last:
            raise UpgradeError("%s: it ended well, and the campaign asks for it again" % shlex.join(argv))
        self._carry_out(made, argv)
        self.last = argv

    def _unsettled(self, name: str, why: choose.Unsettled) -> None:
        """Settle by its row of `remedies.REMEDIES` what the rules of the phase `name` do not: the one place where such a word is looked at. The phase goes on from there, unless the row waits or asks."""
        self.dossier.journal(why.question, "%s: %s" % (name, why.figures))
        remedies.REMEDIES[why.question](self, self._opened(), why)
        self.last = None  # the command that was the last one can be the right one again

    def _ended(self, made: campaign.Campaign, job_id: str) -> None:
        """Wait for a job of the campaign. An exit code that is a result is in the files of its phase, where the rules read it."""
        self._job(made, job_id, stopped=settle.RESULTS.get(_read(jobs._job_path(made, job_id))["argv"][0]))

    def _carry_out(self, made: campaign.Campaign, argv: list) -> None:
        """Run a command of the campaign, and wait for the jobs that it starts. A decision is written in the plan first, so that a runner that is killed between the two makes both again."""
        if argv[0] in ("decide", "skip"):
            made.plan_note(argv[2], argv[3])
        before = _jobs(made)
        if argv[0] == "fetch":
            return self._bring(argv)
        if argv[0] == "adopt":
            code, text = self._install(argv)
        else:  # the intake judges the engines by the memory that is free, and the numerics plan by it the two starts that they compare, which `adopt` compares with that of the model
            with self._card(argv[0]) if argv[0] in ("intake", "numerics") else contextlib.nullcontext():
                code, text = self._command(argv, script=argv[0].startswith("scripts/"))
        if code and code != settle.RESULTS.get(argv[0]):
            closes = settle.refused(made, self.config, self.doc, argv, text)
            if closes is None:
                raise UpgradeError("%s: exit code %d\n%s" % (shlex.join(argv), code, _end(text)))
            if closes:
                self._carry_out(made, closes)
        for job_id in _jobs(made):
            if job_id not in before:
                self._ended(made, job_id)

    @contextlib.contextmanager
    def _card(self, name: str) -> Iterator[bool]:
        """Hold the launcher's card for the phase `name` while the body runs, as every measurement does: the picture, the clip, the calibration or the other campaign that is at work on it ends first, then the engine of his chat
        is stopped. Whether something was at work. The stop of the launcher's page (`launcher.stop_engine`) would cut each of them in the middle."""
        waited = []

        def waits(code: str) -> None:
            waited.append(code)
            self._say(name, "running", "Aspetto che la scheda video si liberi")

        # The lock first, as in every hold of overgear (`series.hold_gpu`): the engine that the reservation stops may be what the holder of the lock measures. What the body runs takes neither of them.
        with gate.gpu_lock(paths.gpu_lock_path(), waits), \
                launcher.reservation(launcher.launcher_url(self.config), "overgear", "upgrade %s: %s" % (self.doc["id"], name), note=self.dossier.printed, api_key=self.config.get("api_key"), on_busy=waits) as hold:
            if hold is None:
                raise Waits("launcher", "Aspetto che firemine torni a rispondere.")
            if waited:
                self._say(name, "running", DOING[name])
            yield bool(waited)

    def _install(self, argv: list) -> tuple[int, str]:
        """`adopt`, at once after a hold of the card, which stops the engine of his chat: it refuses beside one, and his chat starts it again with the first word that he writes. It runs after the hold and not under it: its
        calibration is the launcher's own work. The queue of his clips can be the first to take the card then, as often as there are clips, so a time that the next hold had to wait for one is no try."""
        remedies.keep_the_record(self)  # again: the measurements took hours
        tries = ADOPT_TRIES
        while tries:
            with self._card("adopt") as waited:
                tries -= not waited
            code, text = self._command(argv)
            if not code or settle.BUSY not in text:
                return code, text
        raise choose.Unsettled("busy", "Un motore del launcher era di nuovo acceso a ognuno dei %d tentativi di installare." % ADOPT_TRIES)

    def _bring(self, argv: list) -> None:
        """Fetch the drafter of a campaign that was taken up, from the find that its report asked for. One that the site does not give is done without, and the rule `drafter` of the record keeps it from being asked for
        again."""
        _, name, repo, quant = argv
        self.doc["find"]["original"], self.doc["model"] = name, self.doc["model"] or choose.model_of(self._opened().state["invariants"]["model"])
        item = next(item for item in choose.files(self._found("original")["repos"]) if (item["repo"], item["quant"]) == (repo, quant))
        self._use(item, files=[])
        try:
            self._fetch(item)
        except _Refused as why:
            self.dossier.journal("drafter", str(why))
            self._rule("drafter", "Il file che lo farebbe scrivere più in fretta non si può scaricare: ne fa a meno.")

    def _without_end(self, made: campaign.Campaign) -> bool:
        """Whether the model repeats itself without end with every engine of the baseline, and what follows was done: the next file gets a campaign. After the last one the reason is in the engines. A newer release is waited
        for when `BUMP_FAMILY` alone reads the model; no release of it would run a model that another engine reads, so the upgrade ends. A campaign that was taken up has no other file, and he is asked."""
        if self.doc["asked"]["campaign"] or not upgradeengines.repeats(made._read_json("series", "baseline", "RESULT.json")):
            return False
        files = self.doc["files"]
        if remedies.next_file(self, made, files, "baseline", "%s ripete le stesse parole senza fine", repeats=True):
            return True
        if not upgradeengines.only_the_family(phases._language_rows(self.app.decide(self._descriptor(files[0]["path"]), self.app.decision_hardware()))):
            raise Ends("%s ripete le stesse parole senza fine con ogni motore di questo PC." % upgradereport.title(self.doc))
        for entry in files:
            entry.pop("repeats", None)  # each of them is measured again on the next release
        self.doc["aged"] = {"pin": trees.pin(BUMP_FAMILY), "date": None, "what": "engine", "says": upgradeengines.REPEATS, "repeats": True}
        text = "%s (upgrade %s)" % (upgradeengines.REPEATS, self.doc["id"])
        made.plan_note("baseline", text)
        self._done(["note", self.doc["slug"], text])
        files = sorted(reversed(files), key=lambda entry: bool({"refusals", "unmeasured"} & set(entry)))  # the best first again: the last that was tried is the first now
        self.doc.update(slug=None, files=files, steps=[step for step in self.doc["steps"] if step["name"] in STEPS[:-1] and step["name"] != "bump"])
        raise Waits("engine", upgradeengines.REPEATS, 24)

    def _newer_engine(self, made: campaign.Campaign, why: settle.Unread) -> None:
        """Move an engine for a model that none reads (`_bump`, which waits for the release that it needs), and set the intake back, whose rows are of the engines of before."""
        if self.moved:
            raise choose.Unsettled("engine", "Un motore è stato aggiornato per questo modello, e nessuno lo legge ancora.")
        if self.doc["reference"] is None:  # a campaign that was taken up had no step that looks at the model
            self.doc["reference"] = {"path": made.state["invariants"]["model"], "original": False}
        self._bump()
        self.moved = True
        self._done(["reopen", self.doc["slug"], "intake", "%s (upgrade %s)" % (why, self.doc["id"])])


# ------------------------------------------------------------------ commands

def _places(made: Upgrade) -> None:
    """Print where the record and the report are."""
    for name in (UPGRADE_FILE, upgradereport.REPORT_FILE):
        print("file: %s" % os.path.join(made.dir, name))


def _next(doc: dict) -> None:
    """Print what goes on with an upgrade that has stopped: what gives his answer, which for one that waits can be to try now; what takes the pause back; and what goes on with one whose job was waiting for the turn."""
    if doc["ask"]:
        print(upgradereport.question(doc)[-1])
    if doc["state"] == "paused":
        print("next: scripts/overgear upgrade --resume %s" % doc["id"])
    elif doc["state"] == "waits" and not doc["ask"]:
        print("next: scripts/overgear upgrade-run %s" % doc["id"])


def _lift(made: Upgrade, doc: dict) -> None:
    """Take back what a pause left in the way of an upgrade that is to go on: the pause of its batch, and its own when no runner had seen it. The batch goes on when the upgrade comes to it: `bump run` and the check of the
    brain take it up from the states of its jobs. (`batch.resume` would start it now, beside another upgrade that is being made.) The caller holds `RUN.lock`."""
    ours = _batch(made, doc)
    if ours and os.path.exists(os.path.join(ours.dir, batch.PAUSE_FILE)):
        batch.lift(ours.id)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(os.path.join(made.dir, PAUSE_FILE))


def answer(upgrade_id: str, ask_id: str, number: int, config: dict, note: Callable[[str], None] = print) -> tuple[str, str | None]:
    """Give his answer `number` (from 1) to the question `ask_id` of an upgrade: (the sentence that tells him what was done, the job that goes on with it, None when it does not go on). `note` gets the sentences before
    that one. PauseError or AnswerError, in Italian, when nothing was done: another press stops or starts what runs, or `Runner.press` says why."""
    with one_press():  # before `RUN.lock`, always: a runner never takes this one
        if upgrade_id not in [made.state["slug"] for made in _every()]:
            raise AnswerError("non c'è nessun aggiornamento %s" % upgrade_id)
        made = Upgrade.open(upgrade_id)
        runner = Runner(made.dir, config, Hands(made.printed), note)
        try:
            with made.only_one():
                says = runner.press(ask_id, number)
                if runner.doc["state"] == "running":
                    _lift(made, runner.doc)
        except _Held:
            raise AnswerError("overgear ci sta ancora lavorando: riprova tra qualche secondo") from None
        forget(upgrade_id)  # what he has answered is no longer what `overgear resume` takes up
        return says, jobs.submit(made, ["upgrade-run", upgrade_id]) if runner.doc["state"] == "running" else None


def _answer(upgrade_id: str, ask_id: str, number: str) -> int:
    """`--answer`. A page shows the last line of a press, so that line is for him, whatever went wrong."""
    try:
        says, job_id = answer(upgrade_id, ask_id, int(number) if number.isdecimal() else 0, firemine_config.load(), _say)
        if job_id:
            jobs.announce(Upgrade.open(upgrade_id), job_id, command="upgrade-wait")
        else:
            _next(Upgrade.open(upgrade_id).read())  # what is left over is asked beside the end
    except (AnswerError, PauseError):
        raise
    except (*ERRORS, OSError) as error:
        raise AnswerError("errore del programma (%s)" % error) from error
    print(says)
    return 0


def pause(upgrade_id: str, config: dict, note: Callable[[str], None] = print) -> dict:
    """Ask for the card back, and return the record as it is then. The runner of the upgrade sees the file within `POLL_S`, stops what works and writes `paused`: nothing waits for that here. When nobody runs it (its runner
    was killed, or it waits for anything but its turn) that is done here. UpgradeError for one that is not going, also when it ended meanwhile."""
    made = Upgrade.open(upgrade_id)
    path = os.path.join(made.dir, PAUSE_FILE)
    _going(made.read(), ("running", "waits"))
    if not os.path.exists(path):  # it may be asked again and again, until its runner sees the file
        fsio.write_text(path, _now() + "\n")
        made.journal("pause", "asked for")
    with contextlib.suppress(_Held):
        Runner(made.dir, config, Hands(made.printed), note).run()
    doc = made.read()
    try:
        _going(doc, ("running", "waits", "paused"))
    except UpgradeError:  # the run that had it ended before it saw the file, which would stop the next one
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        raise
    return doc


def resume(upgrade_id: str) -> str:
    """Take the pause back (`_lift`), or go on with an upgrade that waits or whose runner was killed: the id of the job that does. UpgradeError, and nothing changed, for one that asks, has ended or is run by a process."""
    made = Upgrade.open(upgrade_id)
    try:
        with made.only_one():
            doc = made.read()
            _going(doc, ("running", "waits", "paused"))
            made.journal("resume", "asked for")
            _lift(made, doc)
            if doc["state"] == "paused":
                made.write({**doc, "state": "running", "ask": None})
    except _Held:
        stops = os.path.exists(os.path.join(made.dir, PAUSE_FILE))  # he was faster than its runner, which has not seen the pause yet or waits for an adoption
        raise Refusal("%s %s." % (upgrade_id, "si sta ancora fermando: riprova tra poco" if stops else "sta già andando avanti")) from None
    return jobs.submit(made, ["upgrade-run", upgrade_id])


def _going(doc: dict, states: tuple) -> None:
    """Refusal when the state of the record is none of these."""
    if doc["state"] not in states:
        asks = "aspetta una tua risposta: la domanda è in scripts/overgear upgrade --show %s" % doc["id"]
        raise Refusal("%s %s." % (doc["id"], {"asks": asks, "paused": "è già in pausa"}.get(doc["state"], "è già finito")))


def _show(upgrade_id: str) -> int:
    """`--show`: how an upgrade is, the newest when he names none, and last what goes on with it. A runner that was killed leaves `running` in the record, and its child: what is said of them comes from the processes."""
    if not upgrade_id and not _every():
        raise Refusal("Non c'è ancora nessun aggiornamento.")
    made = Upgrade.open(upgrade_id) if upgrade_id else _every()[-1]
    running = [job_id for job_id in _jobs(made) if jobs.current(jobs._job_path(made, job_id))["state"] == "running"]
    doc, cut = made.read(), False  # after the look at its jobs: one that has ended meanwhile wrote how
    if doc["state"] == "running" and not running:
        with contextlib.suppress(_Held), made.only_one():  # the command `upgrade`, which makes the first steps with no job, would hold it
            cut = True
    says = upgradereport.state(doc)
    if doc["state"] == "running":
        says = "Si è interrotto: per riprendere scripts/overgear upgrade --resume %s" % doc["id"] if cut else "Ci sto lavorando."
    print("%s, %s: %s" % (doc["id"], upgradereport.title(doc), says))
    if doc["context"]:
        print("Contesto: %s token" % choose._number(doc["context"]))
        print("File: %s" % ", ".join("%s (%s)" % (entry["label"], choose._gb(entry["size"])) for entry in doc["files"]))
    for step in doc["steps"]:
        print("- %s%s" % (step["says"], "" if step["state"] == "done" else " (non finito)"))
    if doc["child"] and _alive(doc["child"]):
        print("Adesso lavora: %s%s" % (shlex.join(doc["child"]["argv"]), " (%s)" % doc["child"]["job"] if doc["child"]["job"] else ""))
    if os.path.exists(os.path.join(made.dir, PAUSE_FILE)) and not cut:
        print("Hai chiesto una pausa: si ferma appena può.")
    _places(made)
    for line in upgradereport.question(doc)[:-1]:
        print(line)
    if running and doc["state"] in ("running", "waits"):
        print("next: scripts/overgear upgrade-wait %s %s" % (doc["id"], running[-1]))
    elif cut:
        print("next: scripts/overgear upgrade --resume %s" % doc["id"])
    else:
        _next(doc)
    return 0


def _pause(upgrade_id: str) -> int:
    doc = pause(upgrade_id, firemine_config.load(), _say)
    if doc["state"] == "paused":
        _next(doc)
        return 0
    print("%s si ferma tra pochi secondi; se sta installando, appena ha finito." % upgrade_id)
    print("next: scripts/overgear upgrade --resume %s" % upgrade_id)
    return 0


def _resume(upgrade_id: str) -> int:
    with one_press():
        job_id = resume(upgrade_id)
        forget(upgrade_id)  # he went on with this one alone
    jobs.announce(Upgrade.open(upgrade_id), job_id, command="upgrade-wait")
    return 0


def _continue() -> int:
    """`--continue`, the command of the timer. While `overgear pause` or `overgear resume` is at work it leaves everything to that press."""
    from overgear import again  # here: again imports this module

    try:
        with one_press():
            again.go_on(firemine_config.load(), _say)
    except PauseError as error:
        print(error)
    return 0


def _cmd_upgrade(args) -> int:
    campaign.refuse_under_executor("upgrade")
    if args.answer:
        if args.words or args.quant or args.context or args.brain or args.campaign:
            raise AnswerError("--answer si scrive da solo, con la domanda e il numero della risposta: per esempio --answer u1 u1-q1 1")
        return _answer(*args.answer)
    for name, act in (("show", _show), ("pause", _pause), ("resume", _resume)):
        if (upgrade_id := getattr(args, name)) is not None:
            if args.words or args.quant or args.context or args.brain or args.campaign:
                raise Refusal("--%s si scrive da solo, con il nome dell'aggiornamento: per esempio --%s u1." % (name, name))
            return act(upgrade_id)
    if args.go_on:
        if args.words or args.quant or args.context or args.brain or args.campaign:
            raise Refusal("--continue si scrive da solo: va avanti con l'aggiornamento che si era fermato.")
        return _continue()
    config = firemine_config.load()
    made = make({"words": " ".join(args.words), "quant": args.quant, "context": args.context, "brain": args.brain, "campaign": args.campaign})
    try:
        doc = Runner(made.dir, config, Hands(made.printed), note=_say).run(until=FOREGROUND)
    except KeyboardInterrupt:  # he stopped the search: `--continue` must not take it up tonight
        _next(pause(made.state["slug"], config, _say))
        raise
    _places(made)
    if doc["state"] == "running":
        jobs.announce(made, jobs.submit(made, ["upgrade-run", doc["id"]]), command="upgrade-wait")
    _next(doc)
    if doc["state"] != "paused":
        return 0
    if getattr(args, "press_log", None):  # the page shows the last line of a press that does not end with 0
        print(doc["ask"]["says"])
    return batch.PAUSED_CODE


def _cmd_run(args) -> int:
    campaign.refuse_under_executor("upgrade")  # the job of `upgrade`, by its own name
    dossier = Upgrade.open(args.id)
    doc = Runner(dossier.dir, firemine_config.load(), Hands(dossier.printed), note=_say).run()
    _places(dossier)
    _next(doc)
    return batch.PAUSED_CODE if doc["state"] == "paused" else 0


def _cmd_wait(args) -> int:
    return jobs.wait(Upgrade.open(args.id), args.job, args.max_minutes, command="upgrade-wait")


def register(subparsers) -> None:
    upgrade_ = cli.add_command(subparsers, "upgrade", "take a model from its name to its adoption with nobody to drive it: say what will be downloaded, then go on as a job", cli.guarded(_cmd_upgrade, ERRORS))
    upgrade_.add_argument("words", nargs="*", metavar="X", help="the model: its name as the user says it, the id of a repository, or the path of a file, which is then the one candidate")
    upgrade_.add_argument("--quant", metavar="Y", help="the user's quantization, which nothing changes (default: the rules choose)")
    upgrade_.add_argument("--context", type=find._positive, metavar="Z", help="the user's context in tokens, which nothing changes (default: the longest that a good file fits at)")
    upgrade_.add_argument("--brain", action="store_true", help="the model becomes the brain of overgear once it is installed")
    upgrade_.add_argument("--campaign", metavar="SLUG", help="take up this campaign where it is, in place of a model")
    one = upgrade_.add_mutually_exclusive_group()
    one.add_argument("--show", metavar="UPGRADE", nargs="?", const="", help="how this upgrade (u1, u2, ...) is: its state, its files, its steps, its question, what works now (default: the newest one)")
    one.add_argument("--pause", metavar="UPGRADE", help="give the card back: stop what this upgrade is doing, an installation once it is whole")
    one.add_argument("--resume", metavar="UPGRADE", help="go on with an upgrade that was paused, that waits, or whose job was killed")
    one.add_argument("--continue", action="store_true", dest="go_on", help="what the timer runs: take up the upgrade whose job is gone, or try again for one that waits; at most one, and nothing that the user stopped")
    one.add_argument("--answer", nargs=3, metavar=("UPGRADE", "QUESTION", "N"), help="give the user's answer N, from 1, to the open question of an upgrade: only what that answer names is deleted")

    run = cli.add_command(subparsers, "upgrade-run", "the job of `upgrade`: go on with an upgrade from its record until it ends, waits, asks or is paused (%d)" % batch.PAUSED_CODE, cli.guarded(_cmd_run, ERRORS))
    run.add_argument("id", help="the upgrade's id: u1, u2, ...")

    wait_ = cli.add_command(subparsers, "upgrade-wait", "print the log of a job of an upgrade as it arrives and return its exit code (124: still running)", cli.guarded(_cmd_wait, ERRORS))
    wait_.add_argument("id", help="the upgrade's id: u1, u2, ...")
    wait_.add_argument("job", help="the job's id, as `upgrade` prints it: j1, j2, ...")
    wait_.add_argument("--max-minutes", type=float, default=jobs.DEFAULT_MAX_MINUTES, help="give up after this long and return 124, the job keeps running (default %(default)g)")
