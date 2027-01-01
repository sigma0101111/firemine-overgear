"""The clues of a campaign and their register: what overgear's own files say and nobody compared.

A *clue* is `{"kind", "key", "says", "italian", "at", "evidence"}`: a gap between what the launcher or the user's rules say and what the arms measured or the files hold, said with the same figures to who fixes it
(`says`) and to the user (`italian`), with the files and the numbers that raised it. One clue is one fix: the arms of the same gap are its evidence, and the same gap in two campaigns is one clue (`clue_id`:
the kind and the key). `DO` says what to do with each, `stops` which new campaigns an open one stops (only those that would meet the same gap) and `KINDS` how each kind is judged:

- `now`: today's code is asked about old files. Raised again after a commit closed it, the fix does not work, and it opens again. An open one that the check of its campaign no longer raises is marked
  (`not_raised`): it stops nothing and waits for the commit that fixed it, and a check that raises it again opens it again. One rule of `owner-rules` is judged so too (`_judged`);
- `then`: it states what ran. It opens again only when the code that ran it was loaded after the clue was closed (`_code_at`).

One that was closed as no defect holds for what was judged (`_beyond`: the same header keys, a gap that is not much larger, the same measurement of the card, the campaigns that had seen it) and opens again, with why, for anything
beyond it.

- `run_checks` makes the clues of a campaign and says what it could not judge, and why; it reads files, holds no GPU, starts no engine and downloads nothing. Each check runs by itself: one that fails loses
  its own clues only. Two of them (`memory_prediction`, `context_left`) ask the launcher's matrix through the App that the arms are started with, always about the start that the arm was on the machine as the
  arm found it (`row_of`) and never about the machine now. A third, `machine_figure`, asks the machine file of now. What cannot be judged raises nothing, and takes no clue away.
- The *register* (`register_path`: `<campaign root>/clues/register.json`) holds every clue of every campaign until it is closed. It is not in the repository: it is written at the end of a GPU
  job, and `overgear.code` fails a code job whose repository changed while it ran. `merge` puts the clues of a check into it and `close` closes one, with the commit that fixed it or with the user's words why
  it is no defect. Both read it again and write it whole under a lock on its directory, as `Campaign._transaction` does with a dossier.
- The *lessons* (`overgear/clues/lessons.json`, in the repository) hold the entry of every clue that was closed. Only `close` writes there, and the commands that call it, `clues close` and `clues land`, commit what it wrote, that file alone.
- What corrects a clue is `overgear.cluefix`: the code job of firemine's own source, its proof, the commit of what passed, and the way back.
- Three reviewed tables are what the checks compare with: `overgear/clues/known-keys.json` (the header keys that the launcher need not read, each with why), `overgear/clues/log-patterns.json` (the lines of
  llama.cpp's log that are known, `benign` or `bad`) and `overgear/clues/counters.json` (the counters of an engine, each with the bound that it should keep and why: `overgear.counters`). A
  line there is how a clue of `header-keys`, `engine-log-unknown` or `engine-counter` that does no harm is settled, and the commit that writes it closes it.
- `check` does all of it for a campaign: the checks, the register, `clues/CLUES.json` and `clues/CLUES.md` of the dossier (in Italian for the user, then the details) and the journal.
- `after_job` is `clues check` at the end of a GPU job (`jobs.tracked` calls it), in a new process: the job has the code of when it started. `campaign.py` reads the register too: `next` lists the open clues of
  its campaign and `new` refuses while one that the new campaign would meet is open.
- One kind, `job-error`, is an error of the program, and no check raises it: `job_error` does, of the exception that ended a job (`jobs.tracked` calls it), and `base_error`, of a check that every change must pass
  and that fails on the unchanged base of a code job, the program in use (`batch` calls it). Each puts one clue into the register and looks at nothing else.

The paths of a clue's evidence are relative to the dossier; in the register and in the lessons, which hold more than one campaign's, they begin with the campaign's name."""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Iterator
from datetime import datetime

from firemine import classify, config as firemine_config, hardware, jsonstore, llama_arch, matrix, registry as firemine_registry
from overgear import adopt, arms, batch, bumpfile, changes, cli, code, counters, drivers, findings, fsio, gate, improve, jobs, llamafindings, logs, machine, paths, profile, trees
from overgear.campaign import ENV_JOB, Campaign, CampaignError, refuse_under_executor
from overgear.common import now as _now
from overgear.cookbook import _is_int
from overgear.counters import MAX_LOG_BYTES, PERF_LOGGER
from overgear.powerlog import _moment

SCHEMA = 1
DIRECTORY = "clues"  # of the campaign root (the register) and of a dossier (its own clues)
REGISTER_FILE = "register.json"
CLUES_FILE, CLUES_MD_FILE = "CLUES.json", "CLUES.md"
LESSONS_FILE = "overgear/clues/lessons.json"  # relative to the repository's root
# The reviewed tables that the checks read, beside this module.
TABLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clues")
KNOWN_KEYS_FILE, PATTERNS_FILE, COUNTERS_FILE = "known-keys.json", "log-patterns.json", os.path.basename(counters.TABLE)
BENIGN, BAD = "benign", "bad"

NOW, THEN = "now", "then"
# How each kind is judged, and the reviewed table whose line settles a clue of it that does no harm.
KINDS = {"memory-prediction": {"judged": NOW}, "context-left": {"judged": NOW}, "header-keys": {"judged": NOW, "table": KNOWN_KEYS_FILE}, "owner-rules": {"judged": THEN}, "engine-log": {"judged": THEN},
         "engine-log-unknown": {"judged": THEN, "table": PATTERNS_FILE}, "engine-counter": {"judged": THEN, "table": COUNTERS_FILE}, "off-card": {"judged": THEN}, "card-held": {"judged": THEN}, "same-start": {"judged": THEN}, "answer-mark": {"judged": THEN}, "unexplained-room": {"judged": THEN},
         "machine-figure": {"judged": NOW}, "job-error": {"judged": THEN}}
# What to do with a clue, by its kind; one of `owner-rules` by the rule that its key begins with.
NO_DRAFTS, NOT_ABLITERATED = "no-drafts", "not-abliterated"
DO = {"memory-prediction": "correct the memory terms of firemine/matrix.py, with these figures in a test",
      "context-left": "tell the user: a larger context is a new campaign, and it is theirs to ask for",
      "header-keys": f"find what the engine does with each key: have firemine/classify.py read it, or list it in overgear/clues/{KNOWN_KEYS_FILE} with why it need not be read",
      NO_DRAFTS: "find why the start had no drafts, correct that, and measure these arms again with them",
      NOT_ABLITERATED: "ask the user and close it with their own words (`clues close <id> --not-a-defect \"<their words>\"`; they go in `quality --not-abliterated-ok` too while that phase is open), or find another "
                       "file of the model",
      "engine-log": "find what made the engine say it and correct that; do not compare the speeds of these arms before",
      "engine-log-unknown": f"name the line in overgear/clues/{PATTERNS_FILE}, as {BENIGN} or as {BAD}, with why",
      "engine-counter": "it is the engine's to change: look for a commit or a pull request with scripts/overgear scout and prscout, or write a patch job; a bound that is wrong is corrected in "
                        f"overgear/clues/{COUNTERS_FILE}, with why",
      "off-card": "do not compare the speeds of these arms; where the card had room (`room:`), the engine allocated in a moment in which the driver had none: write a patch job for it; where it had none (`full:`), correct "
                  "what the launcher counts for such a start in firemine/matrix.py",
      "card-held": "an arm that lacks the room has what nobody uses moved off by itself (`card_room` of the arm): what is left is in use. See who holds the card (`card_holders` of the arm) and get it off: a desktop draws on the GPU that the firmware names first (`boot_vga` in /sys/bus/pci/devices/<address>/), which the setup of the PC's "
                   "firmware decides; a start that was refused for it is made again then",
      "same-start": "do not compare the speeds of the two series. Look at what differs in their records: memory off the card is the clue `off-card`, a clock that was lower is a setting or the heat of the card; measure again what "
                    "was judged between them",
      "answer-mark": "the speeds hold. Find why the engine leaves the mark: a file that calls another token its end is corrected in its keys, an engine that misreads the chat template needs a patch job",
      "unexplained-room": "find where the time goes, and give the part a rule in overgear/findings or correct the one that let it pass",
      "machine-figure": "measure the machine again while nothing else uses the card (`scripts/overgear machine --again`); where the figure stays under the product's, correct the program that reads the card's memory, "
                        "overgear/native/vram.cpp: the machine is measured again by itself after that",
      "job-error": "correct the code that the error names, with a test that raises it"}
GUIDE = "overgear/docs/procedure/clues.md", "Clues of a campaign"  # the page that says it with when and by whom
WHEN = f"fix a clue between two campaigns, never in the middle of a series ({GUIDE[0]}, {GUIDE[1]})"
EVERY = "every model"  # what `stops` says of a clue that any new campaign would meet

# Why a clue is open again whose repair `cluefix.undo` took back, and what the user reads.
TAKEN_BACK = "its repair was taken back"

OPEN, CLOSED, NOT_A_DEFECT = "open", "closed", "not-a-defect"
# What a check did with a clue, in the order of the reports, each with its word for one and for more than one in the Italian summary.
NEW, REOPENED, SEEN, GONE = "new", "reopened", "seen", "gone"
OUTCOMES = {NEW: ("indizio nuovo", "indizi nuovi"), REOPENED: ("riaperto", "riaperti"), SEEN: ("già noto", "già noti"), GONE: ("non più rilevato", "non più rilevati")}
ENTRY_KEYS = {"id", "kind", "key", "says", "italian", "status", "first_seen", "seen", "not_raised", "evidence", "closed", "reopened"}

# What a check could not judge (`NotJudged`): the launcher answered and its answer has no figure to compare with, this checkout cannot ask (the engine is not built in it, or cannot start; the card was not measured), nothing can (a model that is not
# registered, a record without the figures), or the check ended in an error. Only the first lets an open clue go.
ANSWERED, NOT_HERE, CANNOT, FAILED = "answered", "not here", "cannot", "failed"
NO_FIGURES = "its record has no figures to compare (an arm of an older overgear)"
ELSEWHERE = "the launcher would place its weights another way now"

# A warning or an error of llama.cpp's own log (`<minutes>.<seconds>.<ms>.<us> <level> <text>`): the lines that a logger of the engine or another engine writes have no such beginning.
LOG_LINE = re.compile(r"\d+\.\d\d\.\d{3}\.\d{3} [WE] (.*)")
# What differs between two lines that say the same: the tensor of a block, what is quoted (not an apostrophe), an address with its letters, a number.
_VARIES = re.compile(r"blk\.\d+\.[\w.]+|(?<!\w)'[^']*'(?!\w)|\"[^\"]*\"|`[^`]*`|0x[0-9a-fA-F]+|[0-9]+")
MAX_LINE = 240  # characters of a log line that a clue keeps
SPILL = "pinned-memory"  # the pattern of the line that says that the card was full: what did not fit went whole to system memory, so what such an arm held of the card says nothing of the room
COUNTER_ARMS = 5  # how many arms outside the bound of a counter, or with memory off the card, are the evidence of a clue, the worst first: the others say the same
HELD_MORE_BYTES = 256 << 20  # how much more of the card other programs hold before an arm than before the one that it is compared with: 26 to 167 MiB in the arms of 2026-12-16 to 2026-12-23, 728 to 1,058 with the desktop on the card
SLOWER_STEP = 1.08  # how much longer a decode step of the same start may be in another series: over it were only a night at a lower clock (1.25) and 1 GiB of the engine off the card (1.11), of 602 arms until 2026-12-30
HAD_ROOM, WAS_FULL = "room", "full"  # whether the card had room for what an engine asked of it and got in the PC's memory

CONCURRENT_LOGGER = PERF_LOGGER + "_CONCURRENT"  # with it the logger times what runs between two barriers, not each product
OVER_FIGURE = 1.03  # how much faster than the machine's figure for the card's memory the product of an engine may read it: the fastest of each profile until 2026-12-29 was 6 to 18 % over the three figures of those weeks (760 to 811 GB/s)

# The share of the time of a decode step, or of a prompt chunk, that a part of the profile may take over its floor with no finding that names it: a part that no rule of the engine's table looks at (the head of
# Nano left 0.033 to 0.045 of a step in its rounds of 2026-12-21), and one that a rule looked at and let pass (the trunk of the same rounds, 0.43 to 0.44).
ROOM_SHARE, LET_PASS_SHARE = 0.03, 0.10

# How far the launcher's prediction of an arm's VRAM may be from what the arm measured: over by more than the first is room left on the table (a smaller context, -ub or cache than fits), under by more
# than the second risks a spill. A card within the second of full is full: the engine may have needed more than it could take.
OVER_BYTES, UNDER_BYTES = 1 << 30, 256 << 20
# How much larger than the one that was judged the gap of a `memory-prediction` closed as no defect may be before it opens again.
JUDGED_MORE_BYTES = 256 << 20
# An engine that put less than this on the card has no model there: a start on another device, or the fake engine of a test.
MIN_MODEL_BYTES = 1 << 30
# The start options that only a start with drafts takes (the adapter refuses them beside `spec` 0), and the options that say where the weights are.
DRAFT_OPTIONS = ("drafter", "draft_vocab", "draft_ubatch")
PLACEMENT_KEYS = ("gpu_layers", "cpu_moe_layers", "moe_cache_mib")

# The commands of the jobs that leave what a check reads (arms of a series, of a probe, of an exploration, the rounds of `improve`; `_names_arm` says which arms are whose). The other jobs that hold the GPU
# write files of their own (`same/`, `kernels/`, `numerics/`, `engine-numerics/`, `experts/`, the refusals, a vocabulary) that no check looks at.
GPU_COMMANDS = ("series", "explore-run", "improve-run", "probe-run")
CHECK_S = 180  # how long the check at the end of a job may take

OUR_CODE = ("overgear", "firemine")  # the packages of the repository whose errors are a `job-error`
# What an OSError says of the machine: no memory for a process or a mapping, a disk that is full, that fails or that was made read only. No code corrects it, and what looks at the machine has its own words.
MACHINE_FAULTS = (errno.ENOMEM, errno.ENOSPC, errno.EIO, errno.EROFS)
TRACEBACK_LINES = 10  # how many of the last lines of a traceback a clue keeps


class CluesError(ValueError):
    """What stops a command. `italian` says it to the user, for the page whose button gave the command; None when nobody wrote it."""

    def __init__(self, message: str, italian: str | None = None):
        super().__init__(message)
        self.italian = italian


class NotJudged(Exception):
    """An arm, or a whole check, that cannot be judged: the text says why, and `asked` is ANSWERED, NOT_HERE or CANNOT."""

    def __init__(self, why: str, asked: str = CANNOT):
        super().__init__(why)
        self.asked = asked


ERRORS = (CluesError, CampaignError, firemine_config.ConfigError, jsonstore.StoreError, adopt.AdoptError, *batch.ERRORS)


def _load(path: str, key: str, kind: type, way_out: str, missing: bool = False) -> dict:
    """The document `{"schema": 1, <key>: a `kind`}` at `path`; with `missing`, an empty one when the file is not there. CluesError, which ends with `way_out`, for a file that is not one."""
    try:
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)
    except FileNotFoundError:
        if missing:
            return {"schema": SCHEMA, key: kind()}
        raise CluesError(f"{path} is missing: {way_out}") from None
    except (OSError, ValueError) as error:
        raise CluesError(f"cannot read {path}: {getattr(error, 'strerror', None) or error}; {way_out}") from None
    if not isinstance(document, dict) or document.get("schema") != SCHEMA or not isinstance(document.get(key), kind):
        raise CluesError(f"{path} is not {{schema: {SCHEMA}, {key}}}; {way_out}")
    return document


def _load_own(path: str, key: str, kind: type, missing: bool = False) -> dict:
    """`_load` of a file of the repository."""
    return _load(path, key, kind, "it is a file of the repository: put a good copy of it back", missing)


def _write(path: str, write, content) -> None:
    """`write(path, content)` (one of `fsio`), its directory made when it is not there; CluesError when it cannot be written."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        write(path, content)
    except OSError as error:
        raise CluesError(f"cannot write {path}: {error.strerror or error}") from None


# ------------------------------------------------------------------ the register

def clue_id(kind: str, key: str) -> str:
    """The name of a clue, the same in every campaign: its kind and the first six digits of its key's sha1."""
    return f"{kind}-{hashlib.sha1(key.encode()).hexdigest()[:6]}"


def register_path(env=None) -> str:
    """The live register: `<campaign root>/clues/register.json`."""
    return os.path.join(paths.campaign_root(env), DIRECTORY, REGISTER_FILE)


def load_register(path: str) -> dict:
    """The register at `path`, `{"schema": 1, "clues": [<entry>, ...]}` in the order the clues were first seen; empty when there is no file. An entry is `{"id", "kind", "key", "says", "italian",
    "status": "open" | "closed" | "not-a-defect", "first_seen": {"campaign", "at"}, "seen": {<campaign>: <the last time that it raised it>}, "not_raised": {<campaign>: <since when its check no longer does>},
    "evidence", "closed": {"commit", "at", "reason"} | None, "reopened": {"campaign" (None: `cluefix.undo` did it), "at", "why"} | None}`; an open one whose `closed` is not None was closed before and opened again, and one that has `reopened`
    alone was raised again after no check of a campaign, or of any, raised it. One that a code job was made for has `fix` too, `{"code": <the job>, "batch": <its batch>, "at"}`.
    CluesError for a file that is no register, and for an entry of a kind that this overgear does not know: every checkout has the same register, and a newer one may have written it."""
    away = f"move it away: `scripts/overgear clues check <slug>` makes it again from each campaign, all but its open `job-error` clues (read those in the file that you moved), and what was closed is in {LESSONS_FILE}"
    register = _load(path, "clues", list, away, missing=True)
    for entry in register["clues"]:
        if not isinstance(entry, dict) or not ENTRY_KEYS <= set(entry):
            raise CluesError(f"{path} has an entry that is no clue ({entry.get('id') if isinstance(entry, dict) else entry!r}); {away}")
        if entry["kind"] not in KINDS:
            raise CluesError(f"{path}: the clue {entry['id']} is of the kind {entry['kind']!r}, which the overgear of {trees.REPO_ROOT} does not know: run this from the checkout that wrote it")
    return register


@contextlib.contextmanager
def _locked(path: str) -> Iterator[None]:
    """Hold the lock of the register at `path` (on its directory, which is made): two jobs that end together keep the clues of both."""
    directory = os.path.dirname(os.path.abspath(path))
    try:
        os.makedirs(directory, exist_ok=True)
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as error:
        raise CluesError(f"cannot open {directory}: {error.strerror or error}") from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _exists(slug: str) -> bool:
    """Whether the campaign `slug` still has its dossier."""
    return os.path.isfile(os.path.join(paths.campaign_root(), slug, "stato.json"))


def is_gone(entry: dict) -> bool:
    """Whether no campaign raises the open entry any more: the last check of each that saw it did not, and one whose dossier was deleted cannot say."""
    return bool(entry["not_raised"]) and all(slug in entry["not_raised"] or not _exists(slug) for slug in entry["seen"])


def _rule(entry: dict) -> str:
    """What `DO` has the entry under: its kind, or, for one of `owner-rules`, the rule that its key begins with."""
    return entry["key"].split(":", 1)[0] if entry["kind"] == "owner-rules" else entry["kind"]


def _judged(entry: dict) -> str:
    """How the entry is judged, NOW or THEN: as its kind is (`KINDS`). A model that is not abliterated is judged NOW, by what the campaign's quality report says: the user's words come after the clue, and once they
    are written there nobody asks him again."""
    return NOW if _rule(entry) == NOT_ABLITERATED else KINDS[entry["kind"]]["judged"]


def stops(entry: dict) -> str | None:
    """The new campaigns that an entry of the register stops, which would meet the same gap: those of `EVERY` model (an engine that drafts with none), those of the models of one architecture, whose name is
    returned (what the launcher counts or does not read of it), or None. An entry that is closed or that no check raises any more stops none, and neither does a model that is not abliterated:
    its own `quality` refuses it."""
    if entry["status"] != OPEN or is_gone(entry):
        return None
    if entry["kind"] == "owner-rules":
        return EVERY if entry["key"].startswith(NO_DRAFTS + ":") else None
    return {"memory-prediction": entry["key"].split(":", 2)[-1], "header-keys": entry["key"]}.get(entry["kind"])


def what_to_do(entry: dict) -> str:
    """What to do with an open entry: `DO`'s words, or, for one that no check raises any more, how it is closed."""
    if not is_gone(entry):
        return DO[_rule(entry)]
    if entry["kind"] == "machine-figure":
        return (f"no check raises it any more: close it with the figure of now when the card was only measured again (scripts/overgear clues close {entry['id']} --not-a-defect \"measured again: <GB/s>\"), or with the "
                "commit that corrected the program (--commit <sha>)")
    what, how = ("the user's words that settled it", '--not-a-defect "<their words>"') if _rule(entry) == NOT_ABLITERATED else ("the commit that fixed it", "--commit <sha>")
    return f"no check raises it any more: close it with {what} (scripts/overgear clues close {entry['id']} {how})"


def _gap(evidence: list) -> int:
    """The largest gap, in bytes, of the arms of a `memory-prediction`."""
    return max((abs(item["numbers"]["predicted_bytes"] - item["numbers"]["measured_bytes"]) for item in evidence), default=0)


def _header_keys_of(evidence: list) -> list:
    """The header's keys that the evidence of a `header-keys` names."""
    return list(dict.fromkeys(item["numbers"]["key"] for item in evidence))


def holds_for(entry: dict) -> str:
    """What the word that an entry is no defect covers, in words (`_beyond` is what compares with it)."""
    if entry["kind"] == "header-keys":
        return f"these {len(_header_keys_of(entry['evidence']))} keys of the header"
    where = "the campaigns that had seen it (%s)" % ", ".join(entry["seen"])
    if entry["kind"] == "machine-figure":
        return f"this measurement of the card in {where}"
    return f"a gap of {_gib(_gap(entry['evidence']) + JUDGED_MORE_BYTES)} at most in {where}" if entry["kind"] == "memory-prediction" else where


def _beyond(entry: dict, clue: dict, slug: str) -> str | None:
    """Why `clue`, raised by the campaign `slug`, goes beyond what was judged when the entry was closed as no defect, None when it does not. The same keys of a header are the same in every campaign; everything else
    was judged of the campaigns that had seen it, and a gap of the memory or a context that fits by its size too. A figure of the machine is one measurement of the card: the word holds neither for one that was made
    after it nor, where the check of `slug` had stopped raising the clue, for any figure that raises it again (the older file is read again when the PC starts with that file's boot configuration)."""
    if entry["kind"] == "header-keys":
        judged = _header_keys_of(entry["evidence"])
        more = [key for key in _header_keys_of(clue["evidence"]) if key not in judged]
        return f"the header has keys that were not judged ({', '.join(more)})" if more else None
    if slug not in entry["seen"]:
        return f"{slug} is not one of the campaigns that were judged ({', '.join(entry['seen'])})"
    if entry["kind"] == "memory-prediction" and _gap(clue["evidence"]) > _gap(entry["evidence"]) + JUDGED_MORE_BYTES:
        return f"the gap is {_gib(_gap(clue['evidence']))} now, and one of {_gib(_gap(entry['evidence']))} was judged"
    if entry["kind"] == "context-left":
        fits, judged = clue["evidence"][0]["numbers"]["fits"], entry["evidence"][0]["numbers"]["fits"]
        return f"a context of {fits} tokens fits now, and one of {judged} was judged" if fits > judged else None
    if entry["kind"] == "machine-figure" and (slug in entry["not_raised"] or _moment(clue["at"]) > _moment(entry["closed"]["at"])):
        return f"the machine file says {clue['evidence'][0]['numbers']['machine_gbps']:.0f} GB/s now (measured {clue['at']}), and the word was not given for that figure"
    return None


def _opens_again(entry: dict, clue: dict, slug: str) -> str | None:
    """Why the entry is opened again by `clue`, raised by the campaign `slug`, None when it stays as it is. One that is no defect opens for what goes beyond what was judged (`_beyond`); one that a commit
    closed always does when it is judged `now` (today's code says it after the fix), and when it is judged `then` only for what was run by code that was loaded after the closing. An open one does when the check of
    `slug`, or every check, had stopped raising it: the mark said that it only waited for its commit."""
    if entry["status"] == OPEN and (slug in entry["not_raised"] or is_gone(entry)):
        return f"the check of {slug} raised it again after it was not raised any more"
    if entry["status"] == NOT_A_DEFECT:
        return _beyond(entry, clue, slug)
    if entry["status"] == CLOSED:
        commit = entry["closed"]["commit"][:12]
        if _judged(entry) == NOW:
            return f"today's code still raises it after {commit}"
        if _moment(clue["at"]) > _moment(entry["closed"]["at"]):
            return f"it ran again with the code of after {commit}"
    return None


def _concerns(item: dict, entry: dict, slug: str) -> bool:
    """Whether what a check of the campaign `slug` could not judge (an item of `run_checks`) is what the entry's evidence of that campaign is: the whole check of its kind, or one of its arms."""
    files = {found["file"] for found in entry["evidence"]}
    return item["kind"] == entry["kind"] and (not item["arms"] or any(f"{slug}/{_arm_file(name)}" in files for name in item["arms"]))


def merge(path: str, slug: str, found: list, now: str, not_judged: list | tuple = ()) -> dict:
    """Put the clues `found` by a check of the campaign `slug` into the register at `path`, and return its entries as `{"new": [...], "reopened": [...], "seen": [...], "gone": [...]}`. An open entry gets the
    words of the last check and the evidence of `slug` in place of what it had of it; a closed one that stays closed is only counted as seen. `gone` are the open ones, judged `now`, that the campaign
    raised before and this check does not: they are marked (`not_raised`), but not when the check could not judge them (`not_judged`, what `run_checks` says it could not; the launcher's answer that the
    start would be another one now is a judgement). One that is raised after its mark is `reopened`."""
    result: dict = {outcome: [] for outcome in OUTCOMES}
    with _locked(path):
        register = load_register(path)
        known = {entry["id"]: entry for entry in register["clues"]}
        raised = set()
        for clue in found:
            name = clue_id(clue["kind"], clue["key"])
            raised.add(name)
            entry = known.get(name)
            why = _opens_again(entry, clue, slug) if entry else None
            if entry is None:
                entry = known[name] = {"id": name, "kind": clue["kind"], "key": clue["key"], "says": clue["says"], "italian": clue["italian"], "status": OPEN,
                                       "first_seen": {"campaign": slug, "at": now}, "seen": {}, "not_raised": {}, "evidence": [], "closed": None, "reopened": None}
                register["clues"].append(entry)
                result[NEW].append(entry)
            elif why:
                if entry["status"] != OPEN:  # not one that lost its mark: nothing was landed, and its job goes on
                    entry.pop("fix", None)
                entry["status"], entry["reopened"] = OPEN, {"campaign": slug, "at": now, "why": why}  # `closed` stays: it says which fix, or which word, did not hold
                result[REOPENED].append(entry)
            else:
                result[SEEN].append(entry)
            entry["seen"][slug] = now
            entry["not_raised"].pop(slug, None)
            if entry["status"] == OPEN:
                entry["says"], entry["italian"] = clue["says"], clue["italian"]
                entry["evidence"] = [item for item in entry["evidence"] if not item["file"].startswith(slug + "/")] + [{**item, "file": f"{slug}/{item['file']}"} for item in clue["evidence"]]
        for entry in register["clues"]:
            if entry["status"] != OPEN or _judged(entry) != NOW or slug not in entry["seen"] or entry["id"] in raised or slug in entry["not_raised"]:
                continue
            if not any(item["asked"] != ANSWERED and _concerns(item, entry, slug) for item in not_judged):
                entry["not_raised"][slug] = now
                result[GONE].append(entry)
        _write(path, fsio.write_json, register)
    return result


def open_clues(path: str, slug: str | None = None, blocking_only: bool = False) -> list:
    """The open entries of the register at `path`: with `slug` those that the campaign has seen, with `blocking_only` those that stop new campaigns, of any model or of one architecture (`stops`)."""
    return [entry for entry in load_register(path)["clues"] if entry["status"] == OPEN and (slug is None or slug in entry["seen"]) and (not blocking_only or stops(entry))]


def _find(path: str, clue: str, register: dict | None = None) -> tuple:
    """(the register at `path`, read here unless it is `register`, its entry `clue`). CluesError when it has none of that name."""
    register = load_register(path) if register is None else register
    entry = next((item for item in register["clues"] if item["id"] == clue), None)
    if entry is None:
        raise CluesError(f"no clue {clue!r} in {path}: `scripts/overgear clues list` names them")
    return register, entry


def _open_entry(path: str, clue: str, register: dict | None = None) -> tuple:
    """`_find` of an entry that is open: CluesError when it is closed."""
    register, entry = _find(path, clue, register)
    if entry["status"] != OPEN:
        raise CluesError(f"clue {clue} is {entry['status']} already ({entry['closed']['commit'] or entry['closed']['reason']})")
    return register, entry


def _fixing_commit(repo: str, commit: str, kind: str) -> str:
    """The full sha of `commit`, which is in the history of `repo`'s branch and changes a file under `tests/`, or the reviewed table of `kind` when it has one (a key or a line that does no harm is settled by its
    line there): CluesError otherwise. A merge is what it brought to its first parent."""
    found = trees._run(repo, "rev-parse", "--verify", "--quiet", commit + "^{commit}")
    if found.returncode:
        raise CluesError(f"no commit {commit!r} in {repo}: commit the fix with its test first")
    sha = found.stdout.strip()
    if trees._run(repo, "merge-base", "--is-ancestor", sha, "HEAD").returncode:
        raise CluesError(f"commit {commit} is not in the history of {repo}: merge the fix first")
    table = KINDS[kind].get("table") and f"overgear/clues/{KINDS[kind]['table']}"
    changed = [name.strip("\n") for name in trees._run(repo, "show", "-z", "--first-parent", "-m", "--name-only", "--format=", sha).stdout.split("\0")]
    if not any(name.startswith("tests/") or name == table for name in changed):
        raise CluesError(f"commit {commit} changes no file under tests/{f' and not {table}' if table else ''}: a clue is closed by a fix that has a test"
                         + (", or by the line of that table that says why it does no harm" if table else ""))
    return sha


def _ask_again(entry: dict, note) -> None:
    """Ask the check of the entry's kind again, with today's code, on the campaigns that saw it and still exist. CluesError when one of them still raises it, and when this checkout cannot ask one (the engine
    is not built in it, the check failed): nothing would then say that the fix works. `note` gets a line for each campaign that nothing can ask any more."""
    config = firemine_config.load()
    for slug in entry["seen"]:
        if not _exists(slug):
            note(f"not asked again: {slug}: its dossier is gone")
            continue
        found, not_judged = run_checks(Campaign.open(paths.campaign_root(), slug), config)
        again = next((clue for clue in found if clue_id(clue["kind"], clue["key"]) == entry["id"]), None)
        if again is not None:
            raise CluesError(f"today's code still raises {entry['id']} in {slug}, so the commit is not its fix: {again['says']}")
        for item in not_judged:
            if _concerns(item, entry, slug):
                if item["asked"] in (NOT_HERE, FAILED):
                    raise CluesError(f"{entry['id']} cannot be asked again in {slug}: {item['why']}; close it from a checkout that can (this one is {trees.REPO_ROOT})")
                note(f"not asked again: {slug}: {item['why']}")


def close(path: str, clue: str, commit: str | None, reason: str | None, repo: str, now: str, note=lambda line: None) -> dict:
    """Close the open clue `clue` of the register at `path` and return its entry: with `commit`, the commit of `repo` that fixed it (`_fixing_commit`; for one that is judged `now` no campaign may still raise it,
    `_ask_again`), or with `reason`, the user's words that say why it is no defect. The entry is appended to the lessons of `repo` (`LESSONS_FILE`) first, and taken back from there when the register cannot
    be written: a clue is closed in both or in neither. Nothing is committed: that is the caller's (`_cmd_close`). `note` gets what could not be asked again."""
    if (commit is None) == (reason is None):
        raise CluesError("a clue is closed by a commit or by the reason why it is no defect, one of the two")
    entry = _open_entry(path, clue)[1]
    if commit is not None:
        commit = _fixing_commit(repo, commit, entry["kind"])
        if _judged(entry) == NOW:
            _ask_again(entry, note)
    elif not reason.strip():
        raise CluesError(f"the reason is empty: the user's words say why {clue} is not a defect")
    lessons_path = os.path.join(repo, LESSONS_FILE)
    with _locked(path):
        register, entry = _open_entry(path, clue)  # again: a check may have ended since
        entry["status"] = NOT_A_DEFECT if commit is None else CLOSED
        entry["closed"] = {"commit": commit, "at": now, "reason": None if reason is None else " ".join(reason.split())}
        lessons = _load_own(lessons_path, "lessons", list, missing=True)
        _write(lessons_path, fsio.write_json, {"schema": SCHEMA, "lessons": lessons["lessons"] + [entry]})
        try:
            _write(path, fsio.write_json, register)
        except CluesError:
            _write(lessons_path, fsio.write_json, lessons)
            raise
    return entry


def _open_again(path: str, was: dict, repo: str, lessons: str | None) -> None:
    """Take `close` back: the entry of the register at `path` is `was` again, whatever was put into the register since, and the lessons of `repo` have the text of before (None: there was no such file)."""
    with _locked(path):
        register = load_register(path)
        register["clues"] = [was if entry["id"] == was["id"] else entry for entry in register["clues"]]
        _write(path, fsio.write_json, register)
        adopt._put_back(os.path.join(repo, LESSONS_FILE), lessons)


# ------------------------------------------------------------------ the clues of a campaign

def _clue(kind: str, key: str, says: str, italian: str, at: str, evidence: list) -> dict:
    return {"kind": kind, "key": key, "says": " ".join(says.split()), "italian": " ".join(italian.split()), "at": at, "evidence": evidence}


def _evidence(file: str, where: str, **numbers) -> dict:
    return {"file": file, "where": where, "numbers": numbers}


def _gib(value: int) -> str:
    return "%.2f GiB" % (value / (1 << 30))


def _gib_it(value: int) -> str:
    return _gib(value).replace(".", ",")


def _tokens_it(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _runs(count: int) -> str:
    return f"{count} arm{'' if count == 1 else 's'}"


def _runs_it(count: int) -> str:
    return f"{count} prov{'a' if count == 1 else 'e'}"


def _names(directory: str) -> list:
    """The names in `directory`, sorted; [] when it is not there."""
    try:
        return sorted(os.listdir(directory))
    except OSError:
        return []


def _intake_model(campaign: Campaign) -> dict:
    """`model` of `intake.json`, {} for a campaign that has none."""
    intake = campaign._read_json("intake.json")
    model = intake.get("model") if isinstance(intake, dict) else None
    return model if isinstance(model, dict) else {}


def _model_name(campaign: Campaign) -> str:
    """The model's name as the user knows it: the intake's, else the campaign's."""
    return _intake_model(campaign).get("name") or campaign.state["slug"]


def _sizes(campaign: Campaign) -> dict:
    """`sizes` of `intake.json`: the card's and the RAM's. NotJudged for a campaign whose intake does not say them, or not the architecture."""
    intake = campaign._read_json("intake.json")
    sizes = intake.get("sizes") if isinstance(intake, dict) else None
    if not isinstance(sizes, dict) or not _is_int(sizes.get("vram_bytes")) or not _is_int(sizes.get("ram_total_bytes")) or not _intake_model(campaign).get("arch"):
        raise NotJudged("intake.json does not say the model's architecture and the sizes of the card and of the RAM")
    return sizes


def _arm_file(name: str, file: str = "arm.json") -> str:
    """The path, relative to the dossier, of a file of the arm that `arm_records` calls `name`."""
    first, second = name.split("/", 1)
    return f"explore/{second}/{file}" if first == "explore" else f"series/{first}/arms/{second}/{file}"


def arm_records(campaign: Campaign) -> list:
    """Every arm that the campaign ran, `[(<series>/<arm> or explore/<name>, its arm.json), ...]`: the arms of the series and of the probes, then the explorations. What an earlier attempt that was killed
    left (`killed-<n>/` in the arm's directory) is not an arm, and a file that cannot be read is left out."""
    names = [f"{sid}/{arm}" for sid in _names(os.path.join(campaign.dir, "series")) for arm in _names(os.path.join(campaign.dir, "series", sid, "arms"))]
    names += [f"explore/{name}" for name in _names(os.path.join(campaign.dir, "explore"))]
    records = [(name, campaign._read_json(*_arm_file(name).split("/"))) for name in names]
    return [(name, record) for name, record in records if isinstance(record, dict) and isinstance(record.get("engine"), str)]


def _planned(campaign: Campaign, name: str) -> dict | None:
    """The arm `name` as it was planned (SERIES.json of its series, EXPLORE.json of an exploration), None when the plan is not there. `arm.json` has the options that ran, with the matrix's own among them."""
    first, second = name.split("/", 1)
    if first == "explore":
        planned = campaign._read_json("explore", second, "EXPLORE.json")
        arms_ = [planned.get("arm")] if isinstance(planned, dict) else []
    else:
        planned = campaign._read_json("series", first, "SERIES.json")
        arms_ = [arm for arm in planned.get("arms") or [] if isinstance(arm, dict) and arm.get("name") == second] if isinstance(planned, dict) else []
    return arms_[0] if arms_ and isinstance(arms_[0], dict) and isinstance(arms_[0].get("options"), dict) else None


def _written(path: str) -> str:
    """When the file at `path` was written, as an ISO time."""
    return datetime.fromtimestamp(os.stat(path).st_mtime).astimezone().isoformat(timespec="seconds")


def _modified(campaign: Campaign, file: str) -> str:
    """`_written` of a `file` of the dossier."""
    return _written(os.path.join(campaign.dir, file))


def _started(campaign: Campaign, name: str, record: dict) -> str:
    """When the arm started, else (a record without the time) when its file was written."""
    started = record.get("started")
    return started if isinstance(started, str) and started else _modified(campaign, _arm_file(name))


def _latest(moments: list) -> str:
    return max(moments, key=_moment)


def _names_arm(argv: list, name: str) -> bool:
    """Whether the campaign's job of the command `argv` (one of `GPU_COMMANDS`) runs the arm that `arm_records` calls `name`: the command has the name of its series, of the probe or of the exploration, and
    `improve-run` runs all that is called `improve-...`."""
    first, second = name.split("/", 1)
    command, asked = {"explore": ("explore-run", second), "probes": ("probe-run", second)}.get(first, ("series", first))
    return argv[:1] == [command] and asked in argv or argv[:1] == ["improve-run"] and asked.startswith("improve-")


def _lab_jobs(campaign: Campaign) -> dict:
    """The files of the jobs that ran the series which the lab's batches made in the campaign, `{sid: [file, ...]}`: those of the batch whose record names the series (`speed` of BATCH.json), and those of the pin
    bump whose final batch it is or was (`final` and `finals_failed` of BUMP.json), which runs it in a job of its own."""
    def records(root: str, file: str) -> list:
        read = [(os.path.join(root, name), campaign._read_json(root, name, file)) for name in _names(root)]
        return [(directory, data) for directory, data in read if isinstance(data, dict)]

    ran_in: dict = {}  # the id of a batch -> the dossiers of the bumps that ran it
    for directory, data in records(bumpfile.bumps_root(), bumpfile.BUMP_FILE):
        for final in [data.get("final"), *(data.get("finals_failed") or [])]:
            if isinstance(final, dict):
                ran_in.setdefault(final.get("batch"), []).append(directory)
    files: dict = {}
    for directory, data in records(batch.batch_root(), batch.BATCH_FILE):
        for entry in data.get("speed") or []:
            if isinstance(entry, dict) and entry.get("campaign") == campaign.state["slug"]:
                files.setdefault(entry.get("sid"), []).extend(os.path.join(ran, "jobs", name) for ran in (directory, *ran_in.get(data.get("id"), []))
                                                              for name in _names(os.path.join(ran, "jobs")) if name.endswith(".json"))
    return files


def _job_spans(campaign: Campaign, files: list) -> list:
    """When the jobs of `files` (relative to the dossier, or whole) ran, `[(begun, ended, the begin as its file has it, its command), ...]`. `ended` is None for one that still runs. One that was killed wrote no
    end and must not count for ever: it ended with the last write of its log, also while nobody has read its file yet (`jobs.current` writes that as its `finished` then)."""
    spans = []
    for file in files:
        job = campaign._read_json(file)
        if isinstance(job, dict) and _moment(job.get("started")):
            ended = job.get("finished")
            if not _is_int(job.get("exit_code")) and not (job.get("pid") and jobs._running(job)):
                with contextlib.suppress(OSError):
                    ended = _modified(campaign, file.removesuffix(".json") + ".log")
            spans.append((_moment(job["started"]), _moment(ended), job["started"], job.get("argv") or []))
    return spans


def _code_at(campaign: Campaign, ran: list) -> str:
    """When the newest code that ran one of the arms `ran` (`[(name, its arm.json), ...]`) was loaded: the start of the job that ran the arm, its own start for one that no job ran. A job runs to its end the code that
    it started with, so what it runs after a fix says nothing against the fix. One that was only under way beside the arm did not run it (a batch that waits for its window is, for hours, and a series that waits for
    the card): it is the campaign's own job whose command names the arm (`_names_arm`), else one that ran the batch that made its series (`_lab_jobs`), the first of two (the second is refused: one process runs
    a series)."""
    own = _job_spans(campaign, [os.path.join("jobs", f"{job}.json") for job in campaign.state["jobs"]])
    lab = {sid: _job_spans(campaign, files) for sid, files in _lab_jobs(campaign).items()}
    loaded = []
    for name, record in ran:
        started = _started(campaign, name, record)
        at = _moment(started)
        for spans in ([span for span in own if _names_arm(span[3], name)], lab.get(name.split("/", 1)[0], [])):
            under_way = [(begun, text) for begun, ended, text, _ in spans if begun <= at and (ended is None or at <= ended)]
            if under_way:
                started = min(under_way)[1]
                break
        loaded.append(started)
    return _latest(loaded)


def _is_llama(engine: str) -> bool:
    """Whether `engine` is a llama.cpp engine: the only ones whose log is read here and whose row predicts its VRAM."""
    try:
        return logs.family(engine) == "llama"
    except ValueError:  # an engine that overgear no longer has
        return False


def _ran_without_drafts(record: dict) -> bool:
    """Whether the arm answered timed requests and its engine did not draft, as its record says (`drafter_active`). A record without the key, an arm that failed and a Strata engine whose log says neither
    (`null`: `arms._drafter_active`) are not judged."""
    if record.get("failed") or "drafter_active" not in record or record["drafter_active"] is True:
        return False
    if record["drafter_active"] is None and not _is_llama(record["engine"]):
        return False
    return any(request.get("timed") for request in record.get("requests") or [])


def _asks_for_no_drafts(planned: dict) -> bool:
    """Whether the plan of an arm turns the drafts off: `spec` 0 or `drafter` `off` (strata-inkling's), as a start option or, for what no option says, in the section of its engine that its `config_patch` lays
    over the configuration."""
    asked = {path[-1]: value for path, value in arms.patch_leaves(planned.get("config_patch") or {})}
    asked.update({name: value for name, value in planned["options"].items() if value is not None})
    return asked.get("spec") == 0 or asked.get("drafter") == "off"


def _no_drafts(campaign: Campaign) -> list:
    """`no-drafts:<engine>` for each engine that ran an arm with no drafts though the drafters phase found one to draft with (an MTP head in the file or a drafter file on disk) and the arm did not ask for
    none. The `arms` of DRAFTERS.json do not say it: they are empty for a drafter that the launcher uses by default."""
    found = campaign._read_json("drafters", "DRAFTERS.json")
    if not isinstance(found, dict):
        return []
    if (found.get("mtp") or {}).get("head") is True:
        where, what, what_it = "mtp.head", "an MTP head in the model's file", "il file del modello sappia scriverle"
    elif (found.get("dflash2") or {}).get("drafter"):
        where, what, what_it = "dflash2.drafter", "a drafter file on disk", "sul disco ci sia il modello che le scrive"
    else:
        return []
    by_engine: dict = {}
    for name, record in arm_records(campaign):
        planned = _planned(campaign, name) if _ran_without_drafts(record) else None
        if planned is not None and not _asks_for_no_drafts(planned):
            by_engine.setdefault(record["engine"], []).append((name, record))
    return [_clue("owner-rules", f"{NO_DRAFTS}:{engine}",
                  f"{_runs(len(ran))} of {engine} answered with no drafts though the campaign found {what}: drafts are on for every model that has a drafter (the user's rule)",
                  f"{_runs_it(len(ran))} di {_model_name(campaign)} con {engine} {'è andata' if len(ran) == 1 else 'sono andate'} senza le bozze (le parole proposte in anticipo, che fanno rispondere più in fretta), "
                  f"benché {what_it}. Le velocità misurate così sono più basse di quelle vere: si trova il perché e si misura di nuovo con le bozze.",
                  _code_at(campaign, ran),
                  [_evidence("drafters/DRAFTERS.json", where)] + [_evidence(_arm_file(name), "drafter_active", drafter_active=record["drafter_active"],
                                                                            timed_requests=sum(1 for request in record["requests"] if request.get("timed"))) for name, record in ran])
            for engine, ran in by_engine.items()]


def _not_abliterated(campaign: Campaign) -> list:
    """`not-abliterated:<slug>` for a chat model that the quality phase found not abliterated and that has not the user's words for it (`quality --not-abliterated-ok`). A phase that was skipped has them in
    its reason."""
    found = campaign._read_json("quality", "QUALITY.json")
    if campaign.state["phases"]["quality"]["status"] == "skipped" or not isinstance(found, dict) or found.get("abliterated") is not False or "not_abliterated_ok" not in found \
            or found["not_abliterated_ok"]:
        return []
    file = "quality/QUALITY.json"
    return [_clue("owner-rules", f"{NOT_ABLITERATED}:{campaign.state['slug']}",
                  "the model is not abliterated and the user's words for it are not recorded (quality --not-abliterated-ok): chat models are abliterated (the user's rule)",
                  f"{_model_name(campaign)} non è una versione abliterated (può rifiutarsi di rispondere) e da nessuna parte c'è scritto che a te va bene. Decidi tu: di' che lo tieni così, oppure si cerca una "
                  "versione abliterated.",
                  _modified(campaign, file), [_evidence(file, "abliterated", abliterated=False, not_abliterated_ok=found["not_abliterated_ok"])])]


def owner_rules(campaign: Campaign) -> list:
    """The user's rules that the campaign's files say were not kept: drafts on (`_no_drafts`), a chat model abliterated (`_not_abliterated`)."""
    return _no_drafts(campaign) + _not_abliterated(campaign)


class _Asked(dict):
    """An empty header that remembers the keys it was asked for."""

    def __init__(self):
        super().__init__()
        self.keys_asked: set = set()

    def get(self, key, default=None):
        self.keys_asked.add(key)
        return default


def launcher_reads(arch: str) -> set:
    """The keys `<arch>.*` of a model's header that the launcher reads, without the prefix: what its classifier asks a header for, so that a key it reads from tomorrow on is no clue from then on."""
    header = _Asked()
    classify._gguf_params(header, arch)
    return {key[len(arch) + 1:] for key in header.keys_asked if key.startswith(arch + ".")}


def known_keys(arch: str) -> dict:
    """The header keys that the launcher need not read of a model of `arch`, `{key: why}` (`overgear/clues/known-keys.json`): those of every architecture, and those that were looked at for this one only. An
    architecture that overgear wrote with a part of its own, `fm-<name>`, has the options of the general one, `fm-composed`, and keys `own.<key>` that nobody has looked at."""
    table = _load_own(os.path.join(TABLES_DIR, KNOWN_KEYS_FILE), "keys", dict)
    return {**table["keys"], **table["by_architecture"].get("fm-composed" if llama_arch.written(arch) else arch, {})}


def header_keys(arch: str, present, read, known, model: str) -> list:
    """The one clue of an architecture whose header has keys (`present`) that the launcher neither reads (`read`) nor has listed as irrelevant (`known`), each key an evidence of it; [] when there is none.
    `model` is the model's name."""
    unread = sorted(set(present) - set(read) - set(known))
    if not unread:
        return []
    named = ", ".join(unread[:6]) + (f" and {len(unread) - 6} more" if len(unread) > 6 else "")
    named_it = ", ".join(f"`{key}`" for key in unread[:3]) + (f" e {_others_it(len(unread) - 3, 'altra', 'altre')}" if len(unread) > 3 else "")
    return [_clue("header-keys", arch, f"the header of {arch} has {len(unread)} key{'' if len(unread) == 1 else 's'} that the launcher neither reads nor lists in overgear/clues/{KNOWN_KEYS_FILE}: {named}",
                  f"Il file di {model} (famiglia {arch}) scrive di sé {_others_it(len(unread), 'cosa', 'cose')} che il launcher non legge: {named_it}. Se una di queste cambia la memoria che serve, il contesto che il "
                  "launcher concede è sbagliato: vanno guardate una per una, e quelle innocue segnate come tali.", _now(),
                  [_evidence("intake.json", f"the model's header, {arch}.{key}", key=key) for key in unread])]


def _others_it(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def _registered(model: dict, config: dict) -> dict:
    """The entry of the campaign's `model` (`intake.json`) in the launcher's registry. NotJudged when there is none."""
    entry = firemine_registry.Registry(config["data_dir"]).get(model["id"]) if model.get("id") else None
    if entry is None:
        raise NotJudged("the model is not registered with the launcher" if model.get("id") else "intake.json does not name the model")
    return entry


def _descriptor(model: dict, config: dict) -> dict:
    """The descriptor of the campaign's `model` in the launcher's registry. NotJudged when it is not registered, and, in the launcher's words, when today's launcher does not read its file."""
    entry = _registered(model, config)
    if entry.get("error") or not entry.get("descriptor"):  # with an error the descriptor is an old one
        raise NotJudged(f"the launcher does not read the model: {(entry.get('error') or {}).get('message') or 'its entry has no descriptor'}")
    return entry["descriptor"]


def _check_header(campaign: Campaign, config: dict) -> list:
    descriptor = _descriptor(_intake_model(campaign), config)
    arch = descriptor["arch"]
    return header_keys(arch, descriptor["params"].get("present") or [], launcher_reads(arch), known_keys(arch), _model_name(campaign))


def log_patterns() -> list:
    """The known lines of llama.cpp's log, `[{"id", "re", "kind": "benign" | "bad", "why"}]` (`overgear/clues/log-patterns.json`), checked; a bad one has `italian` too, what the line means for the user, and
    may have the groups `is` and `most` (`engine_log`).
    CluesError for a table that cannot be used."""
    path = os.path.join(TABLES_DIR, PATTERNS_FILE)
    patterns = _load_own(path, "patterns", list)["patterns"]
    for pattern in patterns:
        if not isinstance(pattern, dict) or pattern.get("kind") not in (BENIGN, BAD) or set(pattern) != {"id", "re", "kind", "why"} | ({"italian"} if pattern["kind"] == BAD else set()):
            raise CluesError(f"{path}: {pattern!r} is not {{id, re, kind ({BENIGN} or {BAD}), why}}, with italian for a bad one")
        try:
            re.compile(pattern["re"])
        except re.error as error:
            raise CluesError(f"{path}: the expression of {pattern['id']} is wrong: {error}") from None
    return patterns


def _warnings_of(path: str) -> list:
    """The warning and error lines of the llama.cpp log at `path`, `[(line number, text)]`: [] for a log that is not there or is larger than `MAX_LOG_BYTES`."""
    try:
        if os.stat(path).st_size > MAX_LOG_BYTES:
            return []
        with open(path, encoding="utf-8", errors="replace") as stream:
            matched = [(number, LOG_LINE.match(line)) for number, line in enumerate(stream, 1)]
    except OSError:
        return []
    return [(number, " ".join(found.group(1).split())) for number, found in matched if found]


def engine_log(campaign: Campaign, patterns: list) -> list:
    """The warning and error lines of the arms' engine logs: `engine-log` for a line of a pattern that is known to be bad, `engine-log-unknown` for one that no pattern names, whose key is the line without what
    differs between two that say the same (`_VARIES`), whatever engine wrote it: one pattern names them all. Only the logs of llama.cpp are read, without those of an arm that ran with the Vulkan logger. A bad line
    whose pattern has the groups `is` and `most` is one only where the first number is above the second: llama.cpp gives back the part of a compute buffer that a context in use for a small part does not need."""
    known = [(re.compile(pattern["re"]), pattern) for pattern in sorted(patterns, key=lambda pattern: pattern["kind"] != BAD)]  # a bad pattern goes before a benign one
    raised: dict = {}  # (kind, key) -> (the pattern or None, the first line's text, [(name, record, first line, lines)])
    for name, record in arm_records(campaign):
        if not _is_llama(record["engine"]) or not isinstance(record.get("env_set"), dict) or PERF_LOGGER in record["env_set"]:
            continue
        here: dict = {}
        for number, text in _warnings_of(os.path.join(campaign.dir, _arm_file(name, "engine.log"))):
            line, pattern = next(((line, pattern) for expression, pattern in known if (line := expression.search(text))), (None, None))
            if pattern is not None and (pattern["kind"] == BENIGN or {"is", "most"} <= set(line.groupdict()) and float(line["is"]) <= float(line["most"])):
                continue
            # what varies goes before the cut: two lines that differ in their length only are cut at the same place
            found = ("engine-log", f"{pattern['id']}:{record['engine']}") if pattern else ("engine-log-unknown", _VARIES.sub("#", text)[:MAX_LINE])
            raised.setdefault(found, (pattern, text[:MAX_LINE], []))
            here.setdefault(found, []).append(number)
        for found, numbers in here.items():
            raised[found][2].append((name, record, numbers[0], len(numbers)))
    clues_ = []
    for (kind, key), (pattern, text, arms_) in raised.items():
        engines = sorted({record["engine"] for _, record, _, _ in arms_})
        ran_it = f"{_runs_it(len(arms_))} di {_model_name(campaign)} con {' e '.join(engines)}"
        says = f"{' and '.join(engines)} {'logs' if len(engines) == 1 else 'log'} "
        if pattern:
            says, italian = says + f"`{text}`: {pattern['why']}", f"{ran_it}: {pattern['italian']}"
        else:
            says += f"a line that overgear/clues/{PATTERNS_FILE} does not name: `{text}`"
            italian = f"{ran_it}: il motore ha scritto un avviso che nessuno ha ancora guardato, `{text}`. Non devi fare niente: chi guida la campagna lo legge una volta e scrive se conta o no."
        clues_.append(_clue(kind, key, says, italian, _code_at(campaign, [arm[:2] for arm in arms_]),
                            [_evidence(_arm_file(name, "engine.log"), f"line {first}", engine=record["engine"], lines=count) for name, record, first, count in arms_]))
    return clues_


def engine_counter(campaign: Campaign, table: list) -> list:
    """`engine-counter` for a counter of `table` (`counters.load_table`) that is outside its bound in an arm, one for each engine. The evidence is the worst workload of each such arm, of the `COUNTER_ARMS` worst
    arms: the value, the bound, the steps and how long one took."""
    raised: dict = {}  # (counter id, engine) -> (the counter, [(name, record, the arm's worst workload, its figures)])
    for name, record in arm_records(campaign):
        read = counters.read(os.path.join(campaign.dir, os.path.dirname(_arm_file(name))), record, table)
        for counter in table:
            for workload, figures in counters.outside(counter, read.get(counter["id"], {}))[:1]:
                raised.setdefault((counter["id"], record["engine"]), (counter, []))[1].append((name, record, workload, figures))
    clues_ = []
    for (id_, engine), (counter, arms_) in raised.items():
        side, should, should_it = ("min", "at least", "almeno") if "min" in counter else ("max", "at most", "al massimo")
        arms_.sort(key=lambda arm: arm[3]["value"], reverse=side == "max")
        evidence = [_evidence(_arm_file(name, "arm.json" if "of" in counter else "engine.log"), f"the timed requests of {workload}", value=figures["value"], **{side: counter[side]}, steps=figures["steps"],
                              step_ms=round(counters.step_ms(record["requests"])[workload], 1)) for name, record, workload, figures in arms_[:COUNTER_ARMS]]
        worst = evidence[0]["numbers"]
        value_it, bound_it = (str(number).replace(".", ",") for number in (worst["value"], counter[side]))
        clues_.append(_clue("engine-counter", f"{id_}:{engine}",
                            f"the counter `{id_}` of {engine} is {worst['value']} a {counter['per']} on {arms_[0][2]} and should be {should} {counter[side]} (the worst of {_runs(len(arms_))} outside the bound: "
                            f"{worst['steps']} steps of {worst['step_ms']} ms): {counter['why']}",
                            f"{_runs_it(len(arms_))} di {_model_name(campaign)} con {engine}: {counter['italian']} (`{id_}`: {value_it} a {'passo' if counter['per'] == 'step' else 'richiesta'}, e dovrebbe essere "
                            f"{should_it} {bound_it}). Non devi fare niente: si cerca una correzione del motore, o se ne scrive una.",
                            _code_at(campaign, [arm[:2] for arm in arms_]), evidence))
    return clues_


def off_card(campaign: Campaign) -> list:
    """`off-card` for the arms in which a part of what the engine asked of the card was in the PC's memory (`engine_memory` of `arm.json`, more than `hardware.ELSEWHERE_BYTES`), which the card then reads over the bus at every
    step: one for the arms of an engine whose card had room for it at that moment (`room:<engine>`: the engine allocated when the driver had not given back yet what was freed), one for those of an engine and an
    architecture whose card had not (`full:<engine>:<arch>`: the launcher counted less than the start needs). What the driver took off a card with room for a moment is no clue (`arms.made_elsewhere`): the series of such an arm gives its word. The evidence is the `COUNTER_ARMS` worst arms. An arm of an older overgear, and one of an engine whose driver
    does not say where its memory is, have no `engine_memory` and raise nothing."""
    raised: dict = {}  # key -> [(name, record, its engine_memory)]
    for name, record in arm_records(campaign):
        memory = record.get("engine_memory")
        had_room = bool(memory) and arms.card_had_room(memory)
        if memory and (arms.made_elsewhere(memory) if had_room else memory["short"]) > hardware.ELSEWHERE_BYTES:
            raised.setdefault(f"{HAD_ROOM}:{record['engine']}" if had_room else f"{WAS_FULL}:{record['engine']}:{_intake_model(campaign).get('arch')}", []).append((name, record, memory))
    clues_ = []
    for key, arms_ in raised.items():
        arms_.sort(key=lambda arm: arm[2]["short"], reverse=True)
        engine, worst, had_room = arms_[0][1]["engine"], arms_[0][2], key.startswith(HAD_ROOM + ":")
        free = "an unknown part" if worst["free"] is None else _gib(worst["free"])
        why = "the card had room for it: it was allocated before the driver had given back what was freed, and stays there" if had_room else "the card had no room for it: the start needs more than the launcher counted"
        why_it = "eppure sulla scheda c'era posto" if had_room else "perché sulla scheda non c'era più posto"
        clues_.append(_clue("off-card", key,
                            f"{_gib(worst['short'])} of the {_gib(worst['requested'])} that {engine} asked of the card were in the PC's memory, with {free} of the card free (the worst of {_runs(len(arms_))}, "
                            f"{worst['samples_off']} of its {worst['samples']} samples): {why}",
                            f"{_runs_it(len(arms_))} di {_model_name(campaign)} con {engine}: {_gib_it(worst['short'])} della memoria del modello erano nella RAM invece che sulla scheda, {why_it}, e così il modello va più "
                            "piano. Non devi fare niente: chi guida la campagna corregge l'avvio e rifà queste prove.",
                            _code_at(campaign, [arm[:2] for arm in arms_]),
                            [_evidence(_arm_file(name), "engine_memory", **{f"{part}_bytes": memory[part] for part in ("short", "requested", "vram", "free")}, samples_off=memory["samples_off"], samples=memory["samples"])
                             for name, _, memory in arms_[:COUNTER_ARMS]]))
    return clues_


def answer_mark(campaign: Campaign) -> list:
    """`answer-mark` for the arms in which two different prompts or more were answered with a mark of the chat template at the end (`mark` of the requests of `arm.json`), which whoever reads the answer sees: one for
    each engine and architecture. One answer alone may be the model's own slip. The evidence is the `COUNTER_ARMS` newest arms. An arm of an older overgear has no `mark` and raises nothing."""
    raised: dict = {}  # key -> [(name, record, {the hash of a prompt: the mark at the end of its answer}, how many prompts)]
    for name, record in arm_records(campaign):
        answers_ = {request["prompt_sha"]: request["mark"] for request in record.get("requests") or [] if "mark" in request}
        marked = {prompt: mark for prompt, mark in answers_.items() if mark}
        if len(marked) >= 2:
            raised.setdefault(f"{record['engine']}:{_intake_model(campaign).get('arch')}", []).append((name, record, marked, len(answers_)))
    clues_ = []
    for key, arms_ in raised.items():
        arms_.sort(key=lambda arm: _moment(_started(campaign, *arm[:2])), reverse=True)
        engine, marked, asked = arms_[0][1]["engine"], arms_[0][2], arms_[0][3]
        marks = ", ".join(sorted(set(marked.values())))
        clues_.append(_clue("answer-mark", key,
                            f"{len(marked)} of the {asked} different prompts of the newest of {_runs(len(arms_))} with {engine} were answered with a mark of the chat template at the end, which the reader sees: {marks}",
                            f"{_runs_it(len(arms_))} di {_model_name(campaign)} con {engine}: in fondo alle risposte resta scritto {marks}, un segno che il motore dovrebbe togliere. Le risposte e la velocità sono giuste. "
                            "Non devi fare niente: chi guida la campagna corregge il file o il motore.",
                            _code_at(campaign, [arm[:2] for arm in arms_]),
                            [_evidence(_arm_file(name), "requests[].mark", marked=len(marked_), prompts=asked_) for name, _, marked_, asked_ in arms_[:COUNTER_ARMS]]))
    return clues_


def _of_the_file(campaign: Campaign) -> list:
    """Every arm of this machine that ran the campaign's model file, `[(its campaign, its name, its arm.json), ...]`, the campaign's own first."""
    root, model = paths.campaign_root(), campaign.state["invariants"]["model"]
    slugs = [campaign.state["slug"], *(slug for slug in _names(root) if slug != campaign.state["slug"])]
    alike = []
    for slug in slugs:
        with contextlib.suppress(CampaignError, OSError, ValueError, KeyError):  # what is no campaign, and one of an overgear that wrote it otherwise
            found = campaign if slug == campaign.state["slug"] else Campaign.open(root, slug)
            if found.state["invariants"]["model"] == model:
                alike += [(found, name, record) for name, record in arm_records(found)]
    return alike


def _full_name(campaign: Campaign, owner: Campaign, name: str) -> str:
    """The arm's name, with its campaign's when that is another one."""
    return name if owner is campaign else f"{owner.state['slug']}/{name}"


def _file_beside(campaign: Campaign, owner: Campaign, name: str) -> str:
    """The path of the arm's record as an evidence of the campaign has it, relative to the campaign's dossier: that of another campaign is beside it."""
    return _arm_file(name) if owner is campaign else f"../{owner.state['slug']}/{_arm_file(name)}"


def _asked(owner: Campaign, name: str, record: dict) -> str | None:
    """What the arm asked the launcher for, as one text: two arms with the same one may still start differently, by what the launcher chose. None for an arm whose plan is not there."""
    planned = _planned(owner, name)
    if planned is None:
        return None
    return json.dumps([record.get("model_id"), record["engine"], planned["options"], *(planned.get(key) or None for key in ("config_patch", "extra_argv", "env"))], sort_keys=True)


def _start_of(record: dict) -> dict:
    """What the launcher chooses by the room that is left on the card, by the command line of the arm: the layers on the card, those whose experts stay in the RAM, the expert cache in MiB and the micro-batch, as numbers
    that are worse when they are smaller. A Strata engine sizes its cache by itself after its start, and no command line says it."""
    layers, experts, cache = _placed(record)
    return {"layers on the card": math.inf if layers == "all" else int(layers), "layers with their experts in RAM": -int(experts), "MiB of expert cache": int(cache),
            "tokens in a micro-batch": int(changes.start_flags(record["argv"]).get("-ub", 512))}


def _drafter_of(record: dict) -> tuple:
    """What the arm drafted with, by its command line: two starts with another drafter need another room, whoever held the card. A launcher that learns to draft by itself changes it for the same plan."""
    flags = changes.start_flags(record["argv"])
    return tuple(flags.get(flag) for flag in arms.DRAFTER_FLAGS)


def _worse_start(record: dict, other: dict) -> str | None:
    """How the start of the arm is worse than that of `other`, in words; None when it is not, and when each is worse in something."""
    here, there = _start_of(record), _start_of(other)
    if any(here[what] > there[what] for what in here):
        return None
    return ", ".join(f"{abs(here[what])} {what} and not {'all' if there[what] == math.inf else abs(there[what])}" for what in here if here[what] < there[what]) or None


def card_held(campaign: Campaign) -> list:
    """`card-held` when other programs held more of the card before an arm's engine started (`vram_before` of `arm.json`) and the start was worse for it: beside an arm of the same model file that asked for the same start, in any
    campaign, with the same drafter and over `HELD_MORE_BYTES` less of the card held, the launcher put less on the card or took a smaller micro-batch (`_worse_start`), or refused the start. What others held says nothing by itself:
    564 MiB before 20 arms of Muse Glimmer changed no start, and 728 MiB before 36 of Qwen4 put the experts of five layers in the RAM. The key is the program that held the most before the newest such arm (`card_holders`), `unknown`
    when it does not say. The evidence is the `COUNTER_ARMS` newest of them, and the arm that the newest is compared with. What a Strata engine did with less room is not seen (`_start_of`)."""
    arms_ = [(owner, name, record, _asked(owner, name, record)) for owner, name, record in _of_the_file(campaign) if _is_int(record.get("vram_before"))]
    worse = []
    for owner, name, record, asked in arms_:
        refused = str(record.get("failed") or "").startswith(arms.REFUSED_PREFIX) and not arms.not_run(record.get("failed"))
        if owner is not campaign or asked is None or not (refused or record.get("argv")):
            continue
        freer = [arm for arm in arms_ if arm[3] == asked and arm[2].get("argv") and record["vram_before"] - arm[2]["vram_before"] > HELD_MORE_BYTES
                 and (refused or _drafter_of(arm[2]) == _drafter_of(record))]
        for other in sorted(freer, key=lambda arm: arm[2]["vram_before"]):
            how = "it was refused" if refused else _worse_start(record, other[2])
            if how:
                worse.append((name, record, how, other))
                break
    if not worse:
        return []
    worse.sort(key=lambda arm: _moment(_started(campaign, *arm[:2])), reverse=True)
    name, newest, how, (owner, freest, before, _) = worse[0]
    holders = newest.get("card_holders") or []
    named = ", ".join(f"{holder['name']} {holder['vram_mib']} MiB" for holder in holders[:3])
    return [_clue("card-held", holders[0]["name"] if holders else "unknown",
                  f"{_gib(newest['vram_before'])} of the card were in use before {name} started, and {_gib(before['vram_before'])} before {_full_name(campaign, owner, freest)}, which asked for the same start: {how} "
                  f"({_runs(len(worse))} so). {'The most is held by ' + named if named else 'The arm does not say by whom'}. The two speeds are of two starts",
                  f"Prima di {_runs_it(len(worse))} di {_model_name(campaign)} altri programmi occupavano {_gib_it(newest['vram_before'])} della scheda video, e il modello è partito peggio di quando ne occupavano "
                  f"{_gib_it(before['vram_before'])}{': il più grande è ' + holders[0]['name'] if holders else ''}. Va più piano solo per questo. Chi guida la campagna guarda chi occupa la scheda; se è il desktop, va spostato "
                  "sull'altra.",
                  _code_at(campaign, [arm[:2] for arm in worse]),
                  [_evidence(_arm_file(arm), "vram_before", vram_before_bytes=record["vram_before"], start=how_) for arm, record, how_, _ in worse[:COUNTER_ARMS]]
                  + [_evidence(_file_beside(campaign, owner, freest), "vram_before", vram_before_bytes=before["vram_before"])])]


def _start_key(record: dict) -> str:
    """The start of an arm as it was made, as one text: the engine's binary and its command line without the port, the variables that were set and whether the requests were sampled."""
    argv = record["argv"][1:]
    ports = {number + step for number, word in enumerate(argv) if word == "--port" for step in (0, 1)}
    return json.dumps([record.get("model_id"), record["engine"], record["binary_sha256"], [word for number, word in enumerate(argv) if number not in ports], record.get("env_set") or {}, bool(record.get("sampled"))],
                      sort_keys=True)


def _from_the_disk(owner: Campaign, record: dict) -> bool:
    """Whether the engine reads experts from the disk while it writes: they stay out of the card, and the files of the model are larger than the RAM. Its steps are then as long as the disk and the page cache make them."""
    if _placed(record)[1] == "0":
        return False
    files, ram = owner.state["invariants"].get("files") or [], (record.get("memory_start") or {}).get("mem_total") or os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return sum(file.get("size") or 0 for file in files) > ram


def _apart(here: object, there: object) -> bool:
    """Whether two figures of two records are different: a number by more than 2 %, anything else when it is not the same. A figure that one side lacks is not."""
    if here is None or there is None:
        return False
    numbers = all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in (here, there))
    return abs(here - there) > 0.02 * max(abs(here), abs(there)) if numbers else here != there


def _differences(record: dict, other: dict) -> str:
    """What else differs between two arms that made the same start, as their records say it: the clocks and the power of the card, the memory off it, what others held of it, the settings of the machine."""
    def figures(arm: dict) -> dict:
        card, memory = arm.get("gpu") or {}, arm.get("engine_memory") or {}
        short, held = memory.get("short"), arm.get("vram_before")
        return {"card clock MHz": card.get("sclk_mhz_median"), "card power W": card.get("power_w_median"), "MiB of the engine off the card": None if short is None else short >> 20,
                "MiB of the card held by others": None if held is None else held >> 20,
                **{key: value for key, value in (arm.get("machine_state") or {}).items() if key not in gate.MACHINE_STATE_NOT_COMPARED}}
    here, there = figures(record), figures(other)
    return ", ".join(f"{what} {here[what]} and {there[what]}" for what in here if _apart(here[what], there.get(what))) or "nothing else that the records say"


def same_start(campaign: Campaign) -> list:
    """`same-start` when an engine made its decode steps `SLOWER_STEP` times as long or more in a series of the campaign as in another series of this machine with the very same start (`_start_key`: the same binary, model file and
    command line): the machine was another one, and nothing that was measured in one of the two may be read beside the other. A series counts by the fastest of its arms of that start, and only with two of them: one arm alone may
    have been the first after a cold file. The steps (`counters.step_ms`) are compared and not the tokens a second, which move with the drafts that were accepted. An engine that reads its experts from the disk is not judged
    (`_from_the_disk`), and neither is an arm of which a part was off a card with room for it (`arms.off_with_room`): the clue `off-card` tells that. One clue for each engine, with the workload that is the furthest apart. The
    evidence is the arms of the slow series and the fastest arm."""
    starts: dict = {}  # start -> {(the campaign's slug, the series): [(campaign, name, record, {workload: ms}), ...]}
    for owner, name, record in _of_the_file(campaign):
        if record.get("failed") or not record.get("argv") or not record.get("binary_sha256") or name.startswith("explore/") or _from_the_disk(owner, record) or arms.off_with_room(record.get("engine_memory")):
            continue
        steps = counters.step_ms(record["requests"])
        if steps:
            starts.setdefault(_start_key(record), {}).setdefault((owner.state["slug"], name.split("/", 1)[0]), []).append((owner, name, record, steps))
    slow: dict = {}  # engine -> [(times as long, workload, the arms of the slow series, the fastest arm), ...]
    for by_series in starts.values():
        pairs = {where: arms_ for where, arms_ in by_series.items() if len(arms_) > 1}
        for (slug, _), arms_ in pairs.items():
            if slug != campaign.state["slug"]:
                continue
            for workload in dict.fromkeys(workload for arm in arms_ for workload in arm[3]):
                timed = [arm for arm in arms_ if workload in arm[3]]
                best = min((arm for each in pairs.values() for arm in each if workload in arm[3]), key=lambda arm: arm[3][workload])
                times = min(arm[3][workload] for arm in timed) / best[3][workload] if len(timed) > 1 else 0
                if times >= SLOWER_STEP:
                    slow.setdefault(best[2]["engine"], []).append((times, workload, timed, best))
    clues_ = []
    for engine, found in slow.items():
        times, workload, timed, (owner, fastest, best, best_steps) = max(found, key=lambda each: each[0])
        _, name, record, steps = min(timed, key=lambda arm: arm[3][workload])
        series_ = list(dict.fromkeys(arm[1].split("/", 1)[0] for each in found for arm in each[2]))
        clues_.append(_clue("same-start", f"{engine}:{best['model_id']}",
                            f"{engine} made a step of {workload} in {steps[workload]:.2f} ms in {name} and in {best_steps[workload]:.2f} ms in {_full_name(campaign, owner, fastest)}, {(times - 1) * 100:.0f} % longer with the same "
                            f"binary and the same start ({len(series_)} series so: {', '.join(series_[:COUNTER_ARMS])}). What else differs: {_differences(record, best)}",
                            f"Lo stesso motore, avviato allo stesso modo con {_model_name(campaign)}, un'altra volta è andato più piano: {(times - 1) * 100:.0f} % di tempo in più per ogni passo. Non è cambiato il motore, è cambiato il "
                            "computer. Non devi fare niente: chi guida la campagna cerca che cosa, e non confronta quelle due misure tra loro.",
                            _code_at(campaign, [arm[1:3] for arm in timed]),
                            [_evidence(_file_beside(campaign, whose, arm), workload, step_ms=round(steps_[workload], 2)) for whose, arm, _, steps_ in [*timed[:COUNTER_ARMS], (owner, fastest, best, best_steps)]]))
    return clues_


def spilled(path: str) -> bool:
    """Whether the engine's log at `path` says that the card was full and that something went to system memory instead (the pattern `SPILL`): what such a start held of the card says nothing of the room that was
    left. The line is of the start: the beginning of a log has it, however large the log is. A log without it proves nothing: the engine writes it for its buffers of the system memory, and says nothing of one of
    the card's that found no room there (`hardware.ELSEWHERE_BYTES`). False for a log that cannot be read."""
    expression = next(pattern["re"] for pattern in log_patterns() if pattern["id"] == SPILL)
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            return re.search(expression, stream.read(MAX_LOG_BYTES)) is not None
    except OSError:
        return False


def _spilled(campaign: Campaign, name: str) -> bool:
    """`spilled` of the arm `name` of the campaign."""
    return spilled(os.path.join(campaign.dir, _arm_file(name, "engine.log")))


def _named_parts(engine: str) -> dict:
    """The parts of a profile that the engine's table of findings looks at, `{part: [the ids of its rules]}`: a rule that goes over the groups of a step's or of a prompt's kernels
    (`over`: `kernel_groups` or `read_groups` of the table) looks at the part of each. NotJudged for an engine whose table is not there or cannot be used."""
    try:
        table = findings.load_table(engine)
    except findings.FindingsError as error:
        raise NotJudged(str(error)) from None
    named: dict = {}
    for rule in table["findings"]:
        for part in [group["part"] for group in table[rule["over"]]] if "over" in rule else [rule["part"]]:
            named.setdefault(part, []).append(rule["id"])
    return named


def _profiles_read(campaign: Campaign) -> list:
    """What the campaign's profiles were read as, `[(file, where in it, engine, the profile's series, its parts and findings), ...]`: each round of the loop of `improve` and the report of `findings`."""
    read = []
    loop = campaign._read_json("improve", "IMPROVE.json")
    if isinstance(loop, dict):
        read += [("improve/IMPROVE.json", f"round {round_.get('n')}, ", loop.get("engine"), (round_.get("profile") or {}).get("sid"), round_) for round_ in loop.get("rounds") or []]
    report = campaign._read_json("findings", "FINDINGS.json")
    if isinstance(report, dict):
        read.append(("findings/FINDINGS.json", "", report.get("engine"), profile.PROFILE_SID, report))
    return [found for found in read if isinstance(found[2], str)]


def _profiled(campaign: Campaign, sid: str | None, file: str) -> str:
    """When the arms of the profile series `sid` ran, else (they are gone) when `file`, which was made from them, was written: the loop writes its file at every step, long after a round's profile."""
    records = [(f"{sid}/{arm}", campaign._read_json("series", sid, "arms", arm, "arm.json")) for arm in _names(os.path.join(campaign.dir, "series", sid, "arms"))] if sid else []
    ran = [(name, record) for name, record in records if isinstance(record, dict)]
    return _code_at(campaign, ran) if ran else _modified(campaign, file)


def unexplained_room(campaign: Campaign) -> list:
    """`unexplained-room` for a part of a profile that takes longer than its floor, by a share of the step or of the chunk, is not bound by the memory, whose figures hold (no `error`) and that no finding of that
    profile names: from `ROOM_SHARE` on when no rule of the engine's table looks at it, from `LET_PASS_SHARE` on when one did and let it pass (the clue names the rule). The table of the parts prints
    it, and nothing else ever did. A part whose milliseconds are in other parts of the profile as well (`cut_by`) is not looked at: those have a floor or a rule each, and say which piece of it is long.

    In the last round of a loop that finished, a finding explains its part only while a job that the loop made of that part may still give something (`improve.may_still_give`): its cures were tried, so without one the part is
    judged as one that a rule let pass, and the clue says that they gave nothing, or which of them could not run and why (`improve` refused them)."""
    arch = _intake_model(campaign).get("arch")
    if not arch:
        return []
    raised: dict = {}
    loop = campaign._read_json("improve", "IMPROVE.json")
    loop = loop if isinstance(loop, dict) and loop.get("rounds") and loop.get("runs") and loop["runs"][-1].get("finished") else None
    cures: dict = {}  # {part: the cures that the finished loop planned for it}
    for entry in (entry for round_ in (loop or {}).get("rounds") or [] for entry in round_.get("plan") or []):
        cures.setdefault(entry["part"], []).append(entry)
    for file, where, engine, sid, read in _profiles_read(campaign):
        named: dict = {}  # {part: the findings that name it}
        for finding in read.get("findings") or []:
            named.setdefault(finding.get("part"), []).append(finding.get("id"))
        tried = {part: list(dict.fromkeys(ids)) for part, ids in named.items() if not any(improve.may_still_give(entry["job"]) for entry in cures.get(part, []) if entry.get("job"))} if loop is not None and read == loop["rounds"][-1] else {}
        rules, fired = {**_named_parts(engine), **tried}, set(named) - set(tried)
        for part in read.get("parts") or []:
            share, least = part.get("room_share"), LET_PASS_SHARE if part["part"] in rules else ROOM_SHARE
            if isinstance(share, (int, float)) and share >= least and not part.get("bound") and not part.get("error") and not part.get("cut_by") and part["part"] not in fired:
                raised.setdefault((engine, part["part"]), []).append((_profiled(campaign, sid, file), part, rules.get(part["part"], []), part["part"] in tried, _evidence(
                    file, f"{where}part {part['part']}", room_share=share, room_ms=part.get("room_ms"), ms=part.get("ms"), floor_ms=part.get("floor_ms"))))
    clues_ = []
    for (engine, name), found in raised.items():
        most, rules, read_ = max(part["room_share"] for _, part, *_ in found) * 100, found[0][2], found[0][1].get("view") == "read"
        ended = next((item for item in reversed(found) if item[3]), None)  # what the last round of a finished loop says goes before what an earlier one did
        looked = f"the rule{'' if len(rules) == 1 else 's'} {' and '.join(rules)} looked at it and let it pass" if rules else "no rule of the engine's table of findings looks at it"
        looked_it = "nessuna regola la guarda" if not rules else f"la regola che la guarda ({rules[0]}) non ha trovato niente da dire" if len(rules) == 1 \
            else f"le regole che la guardano ({', '.join(rules)}) non hanno trovato niente da dire"
        costliest = ""
        if ended:
            ids, top = ended[2], ended[1].get("top") or []
            one, planned = len(ids) == 1, cures.get(name, [])
            never = {entry["id"]: entry["why"] for entry in planned if entry.get("state") == improve.REFUSED and not entry.get("tries")}
            could_not = "; ".join(f"{cure} ({why})" for cure, why in never.items())
            named_by = f"{' and '.join(ids)} {'names' if one else 'name'}"
            named_by_it = f"{'la regola' if one else 'le regole'} {' e '.join(ids)} {'propone' if one else 'propongono'}"
            if never and len(never) == len({entry["id"] for entry in planned}):
                looked = f"none of the cures that {named_by} could run: {could_not}"
                looked_it = f"nessuna delle correzioni che {named_by_it} poteva partire"
            else:
                looked = f"the cures that {named_by} were tried and gave nothing{f', but for those that could not run: {could_not}' if never else ''}"
                looked_it = f"le correzioni che {named_by_it} sono state provate e non hanno dato niente{', tranne quelle che non potevano partire' if never else ''}"
            costliest = f"; the costliest of it: {', '.join('%s (%d %%)' % (each['name'], round(each['share'] * 100)) for each in top)}" if top else ""
        clues_.append(_clue("unexplained-room", f"{engine}:{arch}:{name}",
                            f"the part `{name}` of {'the reading of a prompt' if read_ else 'a decode step'} of {engine} takes longer than the least that this machine could do it in (its floor): by {most:.1f} % of the "
                            f"{'chunk' if read_ else 'step'} at the most, and {looked}{costliest}",
                            f"Mentre {_model_name(campaign)} {'legge un prompt' if read_ else 'risponde'} con {engine}, una parte del calcolo (`{name}`) è più lenta del meglio che questa scheda può fare: vale fino al "
                            f"{f'{most:.1f}'.replace('.', ',')} % del tempo di {'lettura' if read_ else 'ogni passo'}, e {looked_it}. Può esserci velocità da guadagnare: non devi fare niente, è da capire.",
                            _latest([moment for moment, *_ in found]), [evidence for *_, evidence in found]))
    return clues_


def machine_figure(campaign: Campaign) -> list:
    """`machine-figure` when a product of an engine read the card's memory more than `OVER_FIGURE` times as fast as the machine file says that it can (`vram_read_gbps` of `overgear.machine`): the figure is too low, and so
    is the room of every part whose floor is made from it. The products are those of the campaign's logs of the serial Vulkan logger (`llamafindings.fastest_product`: a matrix that the card's cache cannot hold, 50 runs or
    more), and the figure is the one of now, so the card measured again takes the clue away. The key is the figure's name, the same in every campaign. The evidence is the `COUNTER_ARMS` fastest arms.
    NotJudged when the machine file has no such figure."""
    products = []
    for name, record in arm_records(campaign):
        logged = record.get("env_set") or {}
        product = llamafindings.fastest_product(os.path.join(campaign.dir, _arm_file(name, "engine.log"))) if PERF_LOGGER in logged and CONCURRENT_LOGGER not in logged else None
        if product:
            products.append((product["gbps"], name, record["engine"], product))
    if not products:
        return []
    facts = machine.facts(measure=False, note=lambda line: None)
    figure = facts["vram_read_gbps"]
    if figure is None:
        why = facts["gpu_note"] or (facts["replaced"] or {}).get("why") or "it was not measured on this boot configuration"
        raise NotJudged(f"the machine file has no figure for the card's memory ({why}): `scripts/overgear machine` measures it", NOT_HERE)
    over = sorted((product for product in products if product[0] > figure * OVER_FIGURE), key=lambda product: -product[0])
    if not over:
        return []
    gbps, _, engine, most = over[0]
    return [_clue("machine-figure", "vram_read_gbps",
                  f"a product of {engine} (`{most['name']}`, the mean of {most['runs']} runs) read the card's memory at {gbps:.0f} GB/s, and the machine file says that it gives {figure:.0f}: every floor that is made from "
                  f"that figure is {(gbps / figure - 1) * 100:.0f} % too high, and a part that has room may read as bound by the memory ({_runs(len(over))} {'has' if len(over) == 1 else 'have'} such a product)",
                  f"Con {_model_name(campaign)} il motore {engine} ha letto la memoria della scheda video a {gbps:.0f} GB al secondo, e la misura che overgear usa come massimo della scheda dice {figure:.0f}. Il massimo vero è "
                  "più alto, e una parte del calcolo che si può ancora accelerare può sembrare già al limite. Non devi fare niente: si misura di nuovo la scheda, e se non basta si corregge il programma che la misura.",
                  facts["at"], [_evidence(_arm_file(name, "engine.log"), product["name"], product_gbps=gbps_, machine_gbps=figure, bytes=product["bytes"], runs=product["runs"])
                                for gbps_, name, _, product in over[:COUNTER_ARMS]])]


# ------------------------------------------------------------------ the clues that ask the launcher

def _reading(config: dict, record: dict, sizes: dict | None) -> dict:
    """The machine as the arm found it, in the shape of `firemine.hardware.probe`: the card's and the RAM's size from `sizes` of `intake.json`, the VRAM that others held (`vram_before`) and the RAM that was
    available (`memory_start`) from the arm's record. The card has no name: the launcher's recorded failures are of a named card, and this arm ran. NotJudged when a figure is missing."""
    start = record.get("memory_start")
    available = start.get("mem_available") if isinstance(start, dict) else None
    figures = [(sizes or {}).get("vram_bytes"), (sizes or {}).get("ram_total_bytes"), available, record.get("vram_before")]
    if not all(_is_int(figure) for figure in figures):
        raise NotJudged(NO_FIGURES)
    card, ram, free, used = (figure >> 20 for figure in figures)
    return {"ram_total_mib": ram, "ram_available_mib": free,
            "gpus": [{"index": config["gpu"], "name": None, "gfx": None, "vram_total_mib": card, "vram_used_mib": used, "display_connected": False}]}


def _as_it_ran(record: dict) -> tuple:
    """(the start options, the `config_patch`) that make the launcher plan the start that the arm of `record` was, by its command line: no drafter (`spec` 0) when it drafted with none, today's default may have
    one; the layers whose experts it kept in the RAM and its expert cache, none among them, which today's plan may count otherwise; and its own K/V type, which the launcher's configuration may have changed
    since. NotJudged for a record without what the launcher is asked with, and for a K/V type that no configuration has."""
    if not isinstance(record.get("options"), dict) or not isinstance(record.get("argv"), list) or any(key not in record for key in ("model_id", "config_patch", "variant")):
        raise NotJudged(NO_FIGURES)
    flags, options = changes.start_flags(record["argv"]), dict(record["options"])
    if "--spec-type" not in flags:
        options = {**{key: value for key, value in options.items() if key not in DRAFT_OPTIONS}, "spec": 0}
    _, layers, cache = _placed(record)
    options.update(cpu_moe_layers=int(layers), moe_cache_mib=int(cache))
    kv = flags.get("-ctk", "f16")  # llama.cpp's own when no flag says it
    if flags.get("-ctv", "f16") != kv:
        raise NotJudged("its K and its V are of two types")
    laid: dict = {"kv_type": kv}
    for key in reversed(arms.config_path(record["engine"])):
        laid = {key: laid}
    return options, arms.patch_config(record["config_patch"] or {}, laid)


def _placed(record: dict) -> tuple:
    """Where the weights of the arm were, by its command line: the layers on the card (`all`), those whose experts stayed in the RAM and the MiB of the expert cache."""
    flags = changes.start_flags(record["argv"])
    return flags.get("-ngl", "all"), flags.get("--n-cpu-moe", "0"), flags.get("--moe-cache-mib", "0")


def _placed_by(row: dict) -> tuple:
    """The same of a row of the matrix, as its start would write it."""
    layers, experts, cache = (row["config"].get(key) for key in PLACEMENT_KEYS)
    return "all" if layers is None else str(layers), str(experts or 0), str(cache or 0)


def _counted_by(row: dict) -> tuple:
    """The same of the weights that `engine_vram` of a row counts: where its start would put them, but for a start that asked for fewer layers of experts in the RAM than the plan needs. The launcher refuses that
    one (the gate `host_layers`), its row has the plan's count, and the figure is of the start as it was asked."""
    layers, experts, cache = _placed_by(row)
    return layers, next((str(gate["params"]["asked"]) for gate in row["gates"] if gate["code"] == "host_layers" and not gate["ok"]), experts), cache


def row_of(config: dict, record: dict, max_context: int | None = None, sizes: dict | None = None, apps: dict | None = None) -> dict:
    """The matrix row that the launcher of `config` makes for the start that the arm of `record` was: its engine, model, variant, options, placement of the experts and K/V type (`_as_it_ran`), with `max_context` in
    place of its own when given, on the machine as the arm found it (`_reading`, with `sizes` of `intake.json`). The one way the checks ask the launcher. `apps` keeps the launcher's App of each configuration from one
    call to the next. NotJudged, with why, when it cannot be asked: an engine that is not llama.cpp's (no other row predicts its VRAM), that is not built here or that an update of the system broke, a record that lacks a figure, a model that is not
    registered, a variant that is gone, options that the engine no longer takes. What is wrong with `config` itself is an error, not a word on the arm. The row is today's plan: whether its placement is the arm's
    is for the caller to look at (`predicted_vram`, `_check_context`)."""
    engine = record["engine"]
    if not _is_llama(engine):
        raise NotJudged(f"nothing predicts the VRAM of {engine}")
    reading, (options, patch) = _reading(config, record, sizes), _as_it_ran(record)
    if max_context is not None:
        options["max_context"] = max_context
    # `the arm`: a refusal begins with the name, and the arms that are refused for one reason are counted together
    spec = arms.ArmSpec(name="the arm", model_id=record["model_id"], engine=engine, options=options, extra_argv=[], env={}, workloads=[], config_patch=patch, variant=record["variant"])
    apps = {} if apps is None else apps
    key = json.dumps([engine, patch, spec.variant], sort_keys=True)
    if key not in apps:
        with tempfile.TemporaryDirectory(prefix="overgear-clues-") as state:  # an App made in the launcher's own directory takes up, or deletes, the GPU reservation that is there
            try:
                apps[key] = arms.arm_app(config, spec, state)
            except arms.ArmError as error:
                arms.arm_app(config, dataclasses.replace(spec, config_patch=None, variant=None), state)  # the launcher's own: when it makes no App either, its error is the one to say
                apps[key] = str(error).removeprefix("arm 'the arm': ")  # kept: it is not tried again for the next arm
    app = apps[key]
    if isinstance(app, str):
        raise NotJudged(app)
    if engine in app.adapters and not app.adapters[engine].is_built():
        raise NotJudged(f"{engine} is not built here", NOT_HERE)
    if app.registry.get(spec.model_id) is None:
        raise NotJudged("the model is not registered with the launcher")
    try:
        return arms.check_arm(app, spec, reading, memory=False)[3]
    except arms.EngineBroken as error:
        raise NotJudged(str(error), NOT_HERE) from None  # it is asked again once the engine is mended
    except arms.ArmError as error:
        raise NotJudged(str(error).split("; ")[0]) from None  # the first problem: the others follow from it, and say the numbers of one arm


def predicted_vram(config: dict, record: dict, sizes: dict | None, apps: dict | None = None) -> int:
    """The most VRAM in bytes that the launcher says the engine of the arm holds at the arm's context (`engine_vram` of its row, with what a request adds to it, as the peak that it is compared with has: a row that
    was limited to another context has the same terms), also for a start that it
    refuses now because its plan needs more layers of experts in the RAM (`_counted_by`): a plan that changed must not take the arm away from the gap that it shows. NotJudged when it says none: `row_of` could not
    ask, the figure is of weights that are not where the arm had them (another start), or the arm had an expert cache, whose size is the room that is left."""
    row = row_of(config, record, sizes=sizes, apps=apps)
    if _counted_by(row) != _placed(record):
        raise NotJudged(ELSEWHERE, ANSWERED)
    context, held = record["options"].get("max_context"), row.get("engine_vram")
    if not held or not _is_int(context):
        raise NotJudged("the launcher says no VRAM for such a start", ANSWERED)
    return held["fixed_bytes"] + round(context * held["context_bytes_per_token"]) + held["peak_bytes"]


def _measured(record: dict) -> int | None:
    """The most VRAM in bytes that the engine of the arm held, None for an arm that never put a model on the card. NotJudged for a record without one of the three figures."""
    if "vram_ready" in record and record["vram_ready"] is None:
        return None
    if not _is_int(record.get("vram_before")) or not _is_int(record.get("vram_ready")) or "vram_peak" not in record:
        raise NotJudged(NO_FIGURES)
    held = max(record["vram_ready"], record["vram_peak"] or 0) - record["vram_before"]  # HIP's peak can be under what it held when it was ready
    return held if held >= MIN_MODEL_BYTES else None


def _unjudged(kind: str, why: str, asked: str, names: list | tuple = (), of: int | None = None) -> dict:
    """What a check of `kind` could not judge: `why`, whether it was `asked`, and the arms (their names, of how many) or, with none, the whole check."""
    return {"kind": kind, "why": why, "asked": asked, "arms": list(names), "of": of}


def memory_prediction(records: list, predict, card_bytes: int, arch: str, model: str, spilled=lambda name: False) -> tuple:
    """(clues, what could not be judged): `over:<engine>:<arch>` and `under:<engine>:<arch>` for the llama.cpp arms of `records` whose VRAM is not what the launcher predicts (`predict(record)`: bytes, or
    NotJudged), by more than `OVER_BYTES` and `UNDER_BYTES`. An arm that filled the card (`card_bytes`) agrees with any prediction above it, one that spilled (`spilled(name)`, by its log) and one that failed
    after its engine was ready say only that the prediction was too small: they did not hold, or may not have reached, what they needed. `model` is the model's name.

    What the card held more than before the start is the most that the engine can have held: another program may have taken a part of it while the arm ran (a window that was opened: 0.7 GiB in four of twelve arms of
    2026-12-30 whose engine asked for the same bytes in all of them). So a prediction is too small only by what the engine itself asked of the card (`engine_memory`), where the driver says it."""
    raised: dict = {}
    left_out: dict = {}
    judged = 0
    for name, record in records:
        if not _is_llama(record["engine"]):
            continue
        try:
            measured = _measured(record)
            if measured is None:
                continue
            predicted = predict(record)
        except NotJudged as why:
            left_out.setdefault((str(why), why.asked), []).append(name)
            continue
        judged += 1
        full = record["vram_before"] + measured >= card_bytes - UNDER_BYTES
        asked_of_it = (record.get("engine_memory") or {}).get("requested")
        where = "vram_ready and vram_peak less vram_before"
        if predicted - measured > OVER_BYTES and not full and not record.get("failed") and not spilled(name):
            side = "over"
        elif (measured if asked_of_it is None else min(measured, asked_of_it)) - predicted > UNDER_BYTES:
            side = "under"
            if asked_of_it is not None and asked_of_it < measured:
                measured, where = asked_of_it, "engine_memory.requested"
        else:
            continue
        raised.setdefault((side, record["engine"]), []).append((abs(predicted - measured), predicted, measured, name, record, where))
    found = []
    for (side, engine), arms_ in raised.items():  # one clue is one fix: its arms are the evidence
        gap, predicted, measured, *_ = max(arms_, key=lambda arm: arm[0])
        cost = "room is left on the card" if side == "over" else "a start may spill"
        figures_it = f"{model} con {engine}: il launcher conta {_gib_it(predicted)} di memoria della scheda e il motore ne ha occupati {_gib_it(measured)}"
        cost_it = (f". Il launcher tiene liberi {_gib_it(gap)} che non servono: con quelli il contesto può essere più lungo o la lettura dei prompt più veloce. Va corretto il conto del launcher." if side == "over"
                   else f", cioè {_gib_it(gap)} di più. Un avvio può non starci, e allora diventa molto lento: va corretto il conto del launcher.")
        found.append(_clue("memory-prediction", f"{side}:{engine}:{arch}", f"the launcher counts {_gib(predicted)} of VRAM for a start of {engine} that held {_gib(measured)}: {_gib(gap)} {side} "
                           f"(the most of {_runs(len(arms_))} of {arch}), so {cost}", figures_it + cost_it, _latest([record.get("started") or _now() for *_, record, _ in arms_]),
                           [_evidence(_arm_file(name), where, predicted_bytes=predicted_, measured_bytes=measured_,
                                      **{key: (record.get("options") or {}).get(key) for key in ("max_context", "ubatch")}) for _, predicted_, measured_, name, record, where in arms_]))
    of = judged + sum(map(len, left_out.values()))
    return found, [_unjudged("memory-prediction", why, asked, names, of) for (why, asked), names in left_out.items()]


def _largest_context(campaign: Campaign) -> int:
    """The largest context of the campaigns of this one's file (the same path, or the same bytes): what the user asked for so far. A campaign that cannot be read says nothing."""
    def files(state: dict) -> set:
        return {state["invariants"]["model"]} | {entry["sha256"] for entry in state["invariants"].get("files") or () if entry.get("sha256")}

    mine, largest = files(campaign.state), campaign.state["invariants"]["context"]
    for slug in os.listdir(os.path.dirname(campaign.dir)):
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            with open(os.path.join(os.path.dirname(campaign.dir), slug, "stato.json"), encoding="utf-8") as handle:
                state = json.load(handle)
            if files(state) & mine:
                largest = max(largest, state["invariants"]["context"])
    return largest


def context_left(campaign: Campaign, ask, room_bytes: int) -> list:
    """`context-left` when a context larger than the campaign's Z, up to the one the model was trained to, fits the card with the weights where they are: `ask(context)` is the row of the campaign's arm at a
    context (NotJudged: it cannot be made) and `room_bytes` the most VRAM that its engine may hold. The trained context is asked first, then its half and so on down to Z. A row that is limited to a context of
    its own above Z says that one. A row at an explicit context is not limited for every model: its VRAM is compared with the room here. A context that another
    campaign of the same file has, or a larger one, is no news: the user asked for it there."""
    z, trained = campaign.state["invariants"]["context"], _intake_model(campaign).get("trained_context")
    if not _is_int(trained) or trained <= z:
        return []
    now, context = ask(z), trained
    while context > z:
        try:
            row = ask(context)
        except NotJudged:  # the launcher makes no start at this context
            row = {"config": {}, "engine_vram": None}
        held = row.get("engine_vram")
        if held and held["context"] > z and _placed_by(row) == _placed_by(now) and held["vram_bytes"] <= room_bytes:
            fits = held["context"]
            if fits <= _largest_context(campaign):
                return []
            return [_clue("context-left", campaign.state["slug"], f"a context of {fits} tokens fits the card with the weights where they are: the campaign's is {z} and the model was trained to {trained}",
                          f"Con {_model_name(campaign)} sulla scheda ci sta un contesto di {_tokens_it(fits)} token, e questa campagna ne usa {_tokens_it(z)}. Decidi tu: se lo vuoi più lungo dillo, è una nuova campagna; "
                          "se ti basta questo, di' che va bene così.", _now(),
                          [_evidence("intake.json", "model.trained_context", context=z, trained_context=trained, fits=fits, vram_bytes=held["vram_bytes"], room_bytes=room_bytes)])]
        context //= 2
    return []


def _base_record(campaign: Campaign, config: dict, records: list, sizes: dict) -> dict:
    """The record of the arm that the loop of `improve` would begin with (`improve.base_arm`: the adopted one, else the confirm's, else the baseline's), the first that ran of those that were started so and that
    the launcher can be asked about (`_reading`, `_as_it_ran`). NotJudged when the campaign has no such arm, or its files are of an overgear that wrote them another way."""
    try:
        spec, _ = improve.base_arm(campaign, config)
    except (*improve.ERRORS, LookupError, StopIteration, TypeError):
        raise NotJudged("the campaign has no arm to begin with (adopted, confirmed or the baseline's)") from None

    def patch_of(record: dict):
        return arms.unheld_patch(config, record.get("config_patch"))  # as `base_arm` leaves off what the launcher's configuration holds of a patch by now

    def can_be_asked(record: dict) -> bool:
        with contextlib.suppress(NotJudged):
            return bool(_reading(config, record, sizes) and _as_it_ran(record))
        return False

    same = [(name, record) for name, record in records
            if not record.get("failed") and (record["engine"], record.get("model_id"), record.get("variant"), patch_of(record)) == (spec.engine, spec.model_id, spec.variant, spec.config_patch or None)
            and all((record.get("options") or {}).get(key) == value for key, value in spec.options.items())]
    asked = [found for found in same if can_be_asked(found[1])]
    if not asked:
        raise NotJudged(NO_FIGURES if same else "no arm of the campaign ran as the one it begins with")
    return min(asked, key=lambda found: _moment(_started(campaign, *found)))[1]


def _check_memory(campaign: Campaign, config: dict, records: list, apps: dict) -> tuple:
    sizes = _sizes(campaign)
    return memory_prediction(records, lambda record: predicted_vram(config, record, sizes, apps), sizes["vram_bytes"], _intake_model(campaign)["arch"], _model_name(campaign),
                             lambda name: _spilled(campaign, name))


def _check_context(campaign: Campaign, config: dict, records: list, apps: dict) -> list:
    sizes, trained = _sizes(campaign), _intake_model(campaign).get("trained_context")
    if not _is_int(trained) or trained <= campaign.state["invariants"]["context"]:
        return []  # nothing to ask, whatever the campaign ran
    base = _base_record(campaign, config, records, sizes)
    predicted_vram(config, base, sizes, apps)  # an arm that the launcher says nothing of is not judged
    if _placed_by(row_of(config, base, sizes=sizes, apps=apps)) != _placed(base):  # nor is one that it refuses now: what fits beside a start that is not made is no context for the campaign
        raise NotJudged(ELSEWHERE, ANSWERED)
    room = sizes["vram_bytes"] - base["vram_before"] - (int(matrix.constants(config.get("cost"))["vram_runtime_reserve_mib"]) << 20)
    return context_left(campaign, lambda context: row_of(config, base, context, sizes, apps), room)


def run_checks(campaign: Campaign, config: dict) -> tuple:
    """(the clues of the campaign, what could not be judged), made from its files and from what the launcher of `config` says of its arms. The second is a list of `{"kind", "why", "asked", "arms", "of"}`: the arms
    (of how many) that the check of `kind` could not judge for one reason, or, with no arm, the whole check; `asked` is ANSWERED, NOT_HERE, CANNOT or FAILED. A check that ends in an error loses its own
    clues and not those of the others."""
    records, apps = arm_records(campaign), {}
    checks = (("memory-prediction", lambda: _check_memory(campaign, config, records, apps)), ("context-left", lambda: (_check_context(campaign, config, records, apps), [])),
              ("owner-rules", lambda: (owner_rules(campaign), [])), ("header-keys", lambda: (_check_header(campaign, config), [])),
              ("engine-log", lambda: (engine_log(campaign, log_patterns()), [])), ("engine-counter", lambda: (engine_counter(campaign, counters.load_table()), [])),
              ("off-card", lambda: (off_card(campaign), [])), ("card-held", lambda: (card_held(campaign), [])), ("same-start", lambda: (same_start(campaign), [])),
              ("answer-mark", lambda: (answer_mark(campaign), [])), ("unexplained-room", lambda: (unexplained_room(campaign), [])),
              ("machine-figure", lambda: (machine_figure(campaign), [])))
    found: list = []
    not_judged: list = []
    for kind, check_ in checks:
        try:
            clues_, left_out = check_()
        except NotJudged as why:
            clues_, left_out = [], [_unjudged(kind, str(why), why.asked)]
        except Exception as error:  # a registry that cannot be read, a configuration that is wrong: the clues of the others do not need it
            clues_, left_out = [], [_unjudged(kind, " ".join(f"the check failed: {type(error).__name__}: {error}".split()), FAILED)]
        found += clues_
        not_judged += left_out
    return found, not_judged


# ------------------------------------------------------------------ a check and its reports

def _stops_words(entry: dict) -> str:
    """What an open entry stops, in words, empty for nothing."""
    what = stops(entry)
    return "" if what is None else f"stops a new campaign of {'any model' if what == EVERY else f'a {what} model'}"


def line_of(entry: dict, outcome: str | None = None, todo: bool = False) -> str:
    """One line of an entry: what it is (`outcome`, else its status), what it stops, what it says and why it opened again; what to do with it with `todo`, for whoever fixes it (a campaign that is under way goes
    on, and the lines of its check do not say it), and always for one that no check raises any more, which waits to be closed."""
    head = ", ".join(filter(None, [f"clue {entry['id']} {outcome or entry['status']}", _stops_words(entry)]))
    line = f"{head} ({entry['kind']}): {entry['says']}"
    if entry["status"] != OPEN:
        return line
    closed = entry["closed"]
    if entry["reopened"]:
        was = "" if not closed else f"; it was closed {'by ' + closed['commit'][:12] if closed['commit'] else 'as no defect: ' + closed['reason']}"
        line += f" [opened again: {entry['reopened']['why']}{was}]"
    return f"{line}. To do: {what_to_do(entry)}" if todo or is_gone(entry) else line


def told(entries: list, slug: str) -> list:
    """The lines that a command prints of the open entries of the campaign `slug`: each one that stops a new campaign, with what comes next for its fix (`cluefix.next_step`), and one for the others, with how many they are and
    the command that lists them."""
    from overgear import cluefix  # here: it stands on this module

    lines = [f"{line_of(entry)}. To do: {cluefix.next_step(entry)}" for entry in entries if stops(entry)]
    others = len(entries) - len(lines)
    return lines + ([f"clues: {others} open that stop{'s' if others == 1 else ''} nothing (scripts/overgear clues list --open --campaign {slug})"] if others else [])


def _count(result: dict) -> str:
    return f"{len(result[NEW])} new, {len(result[REOPENED])} reopened, {len(result[SEEN])} seen before, {len(result[GONE])} not raised any more"


def _not_judged_line(item: dict) -> str:
    return f"not judged: {item['kind']}{f' of {len(item['arms'])} of {item['of']} arms' if item['arms'] else ''}: {item['why']}"


def _numbers(numbers: dict) -> str:
    return ", ".join(f"{name} {json.dumps(value, ensure_ascii=False)}" for name, value in numbers.items()) or "-"


def _italian_line(entry: dict, slug: str, outcome: str | None = None) -> str:
    """The line of an open entry in the summary for the user of the campaign `slug`: what it stops, what it says, why it is there again and which other campaigns still raise it when this one does not. A question
    that no check raises any more is not put to him again."""
    what, closed = stops(entry), entry["closed"]
    stopped = "" if what is None else "**Ferma ogni nuova campagna.** " if what == EVERY else f"**Ferma le nuove campagne dei modelli {what}.** "
    again = "" if not entry["reopened"] else f" (Riaperto: la riparazione {closed['commit'][:12]} è stata tolta.)" if entry["reopened"]["why"] == TAKEN_BACK else " (Riaperto: non risultava più, poi è risultato di nuovo.)" if not closed else f" (Riaperto: la correzione {closed['commit'][:12]} non è bastata.)" if closed["commit"] \
        else f" (Riaperto: è più di quello che avevi detto non essere un difetto, «{closed['reason']}».)"
    others = [other for other in entry["seen"] if other not in entry["not_raised"]]
    left = f" (Qui non risulta più, in {', '.join(others)} sì.)" if slug in entry["not_raised"] and not is_gone(entry) else ""
    said = "La domanda sulla versione non abliterated ha già la sua risposta." if is_gone(entry) and _rule(entry) == NOT_ABLITERATED else entry["italian"] + again + left
    return f"- {'Nuovo. ' if outcome == NEW else ''}{stopped}{said} (`{entry['id']}`)"


def _markdown(slug: str, now: str, result: dict, entries: list, not_judged: list) -> str:
    """CLUES.md: the summary for the user in Italian (the open clues, those that stop a new campaign first, and the others as a count), then each open clue with what to do and its evidence in English. `entries`
    are the register's that the campaign saw, after the check whose `result` is what `merge` did."""
    outcome_of = {entry["id"]: outcome for outcome in OUTCOMES for entry in result[outcome]}
    opened = [entry for entry in entries if entry["status"] == OPEN]
    here = sorted((entry for entry in opened if not is_gone(entry)), key=lambda entry: stops(entry) is None)  # a stable sort: the register's order inside each
    fixed, closed = [entry for entry in opened if is_gone(entry)], [entry for entry in entries if entry["status"] != OPEN]
    lines = [f"# Indizi di {slug}", "", ", ".join(f"{len(result[outcome])} {words[len(result[outcome]) != 1]}" for outcome, words in OUTCOMES.items())
             + f" (controllo del {datetime.fromisoformat(now):%d/%m/%Y alle %H:%M})."]
    if here:
        lines += ["", "Aperti:" if stops(here[0]) else "Aperti, nessuno ferma una nuova campagna:", "", *(_italian_line(entry, slug, outcome_of.get(entry["id"])) for entry in here)]
    if any(map(stops, here)):
        lines += ["", "Un indizio che ferma le nuove campagne si toglie in tre modi: la correzione, con la prova che funziona; la tua parola che non è un difetto, che vale per quello che è stato guardato e non per altro; "
                  "la tua parola che la nuova campagna parte lo stesso. Basta dirlo: le tue parole restano scritte."]
    if fixed:
        lines += ["", "Non risultano più, vanno solo chiusi:", "", *(_italian_line(entry, slug) for entry in fixed)]
    if closed:
        lines += ["", "Un altro indizio di questa campagna è già chiuso." if len(closed) == 1 else f"Altri {len(closed)} indizi di questa campagna sono già chiusi."]
    if opened:
        lines += ["", "## Details", "", "How each is closed: `scripts/overgear clues close <id> --commit <sha>` with the commit that fixed it, or, only with the user's own words, `--not-a-defect \"<their words>\"` "
                  "(for a machine-figure whose card was only measured again, the new figure), which holds for what was judged (these header keys, a gap of the memory no more than 256 MiB larger, this measurement of the card, the campaigns that had seen it) and opens again beyond it. "
                  f"When: {WHEN}."]
    for entry in here + fixed:
        elsewhere = [other for other in entry["seen"] if other != slug]
        lines += ["", f"### {entry['id']}", "", line_of(entry, outcome_of.get(entry["id"]), todo=True), "", f"Kind {entry['kind']}, key `{entry['key']}`, first seen {entry['first_seen']['at']} in {entry['first_seen']['campaign']}"
                  + (f", also seen in {', '.join(elsewhere)}" if elsewhere else "") + ".", "", "| File | Where | Numbers |", "|---|---|---|"]
        lines += ["| `%s` | %s | %s |" % tuple(cell.replace("|", "\\|") for cell in (item["file"].removeprefix(slug + "/"), item["where"], _numbers(item["numbers"])))
                  for item in entry["evidence"] if item["file"].startswith(slug + "/")]
    if not_judged:
        lines += ["", "## Not judged", "", *(f"- {_not_judged_line(item).removeprefix('not judged: ')}{f' ({', '.join(item['arms'])})' if item['arms'] else ''}" for item in not_judged)]
    return "\n".join(lines) + "\n"


def check(campaign: Campaign, config: dict, register: str | None = None, note=print) -> dict:
    """Run the checks on the campaign, merge what they found into the register and write `clues/CLUES.json` and `clues/CLUES.md` of the dossier; `note` gets the clues that are new or open again and stop a new
    campaign and those that are not raised any more, a line with the counts, and one for each reason why something could not be judged. The journal (kind `clues`) has every clue that is new, open again or not
    raised any more, and nothing when none is. `register` is another register than the campaign root's own: the two files are then written beside it, and nothing in the dossier. Returns what `merge`
    did, with `files`, the paths of the two, and `not_judged` (`run_checks`)."""
    slug, now, own = campaign.state["slug"], _now(), register is None
    path = register_path() if own else os.path.abspath(register)
    found, not_judged = run_checks(campaign, config)
    result = merge(path, slug, found, now, not_judged)
    entries = [entry for entry in load_register(path)["clues"] if slug in entry["seen"]]
    status_of, named = {entry["id"]: entry["status"] for entry in entries}, [(clue_id(clue["kind"], clue["key"]), clue) for clue in found]
    document = {"slug": slug, "checked": now, "register": path, **{outcome: [entry["id"] for entry in result[outcome]] for outcome in OUTCOMES}, "not_judged": not_judged,
                "clues": [{"id": name, "status": status_of[name], **clue} for name, clue in named]}
    directory = os.path.join(campaign.dir, DIRECTORY) if own else os.path.dirname(path)
    files = [os.path.join(directory, CLUES_FILE), os.path.join(directory, CLUES_MD_FILE)]
    _write(files[0], fsio.write_json, document)
    _write(files[1], fsio.write_text, _markdown(slug, now, result, entries, not_judged))
    changed = [(entry, line_of(entry, "not raised any more" if outcome == GONE else outcome)) for outcome in (NEW, REOPENED, GONE) for entry in result[outcome]]
    if own and changed:
        campaign.journal("clues", "\n".join([_count(result), *(line for _, line in changed)]))
    for entry, line in changed:
        if stops(entry) or is_gone(entry):
            note(line)
    opened = [entry for entry in entries if entry["status"] == OPEN]
    stopping = sum(1 for entry in opened if stops(entry))
    note(f"clues of {slug}: {_count(result)}; {len(opened)} open, {stopping or 'none'} stop{'s' if stopping == 1 or not stopping else ''} a new campaign"
         + (f" (scripts/overgear clues list --open --campaign {slug})" if opened else ""))
    for item in not_judged:
        note(_not_judged_line(item))
    return {**result, "files": files, "not_judged": not_judged}


def after_job(job_path: str, code: int, note=print) -> None:
    """`clues check` the campaign of the job file `job_path` once its command has ended with `code` (`jobs.tracked`): for a job whose files the checks read (`GPU_COMMANDS`) and that nobody stopped, whether it did
    its work or failed, and whose directory is a campaign's (a duel's has no `stato.json`). It is a new process, without the job's own variable: the job runs the code of when it started, which may be hours
    before a fix, and the check must neither ask that code nor write the job's end. `note` gets the lines that it prints; CluesError when it fails or takes over `CHECK_S` seconds."""
    dossier = os.path.dirname(os.path.dirname(os.path.abspath(job_path)))
    if code in (jobs.INTERRUPT_CODE, jobs.TERM_CODE) or not os.path.isfile(os.path.join(dossier, "stato.json")):
        return
    with open(job_path, encoding="utf-8") as handle:
        command = json.load(handle).get("argv") or [None]
    if command[0] not in GPU_COMMANDS:
        return
    env = {name: value for name, value in os.environ.items() if name != ENV_JOB}
    env.update(PYTHONPATH=os.pathsep.join(filter(None, (trees.REPO_ROOT, env.get("PYTHONPATH")))), PYTHONSAFEPATH="1", PYTHONIOENCODING="utf-8")
    try:
        ended = subprocess.run([sys.executable, "-m", "overgear", "clues", "check", os.path.basename(dossier)], env=env, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
                               timeout=CHECK_S, check=False)
    except subprocess.TimeoutExpired:
        raise CluesError(f"it did not end in {CHECK_S} s (scripts/overgear clues check {os.path.basename(dossier)} runs it again)") from None
    for line in ended.stdout.splitlines():
        note(line)
    if ended.returncode:
        said = [line for line in ended.stderr.splitlines() if line.strip()]
        raise CluesError(said[-1].removeprefix("overgear: ") if said else f"exit code {ended.returncode}")


# ------------------------------------------------------------------ the errors of the program

def _program_error(path: str, key: str, says: str, italian: str, at: str, note, where: str, **numbers) -> dict | None:
    """Put the `job-error` of `key` into the register, with the file `path`, `where` and `numbers` as its evidence, and return its entry; `note` gets its line. The campaign that saw it is the first folder of `path`
    below the campaign root: a campaign, `lab` or `duels`. None, with nothing written, for a file that is not below it. Nobody looked for the clues of the other kinds, so none of them is taken away."""
    slug, _, file = os.path.relpath(path, paths.campaign_root()).partition(os.sep)
    if slug == os.pardir or not file:
        return None
    others = [_unjudged(kind, "only an error of the program was looked at", NOT_HERE) for kind in KINDS if kind != "job-error"]
    result = merge(register_path(), slug, [_clue("job-error", key, says, italian, at, [_evidence(file, where, **numbers)])], _now(), others)
    [(outcome, entry)] = [(outcome, entry) for outcome in OUTCOMES for entry in result[outcome]]
    note(line_of(entry, outcome))
    return entry


def _line_that_ran(frame: traceback.FrameSummary, file: str, started: str) -> str:
    """The text of the line that `frame` ran, in our `file`, when its process began at `started`. A job runs for hours the code that it loaded, and a commit made meanwhile moves the lines of the file that `frame.line`
    is read from: the error that the commit corrected would then be a new clue, with the text of another line. So a file that was written since is read as the checkout had it when the job began
    (`HEAD@{<started>}`), or as it is now when git does not have it."""
    if os.path.isfile(frame.filename) and _moment(_written(frame.filename)) <= _moment(started):
        return frame.line
    then = trees._run(trees.REPO_ROOT, "show", f"HEAD@{{{started}}}:{file}")
    lines = [] if then.returncode else then.stdout.split("\n")
    return lines[frame.lineno - 1].strip() if frame.lineno <= len(lines) else frame.line


def job_error(job_path: str, error: BaseException, note=print) -> dict | None:
    """The clue of the exception that ended the job of the file `job_path` (`jobs.tracked`), as its entry of the register. Its key is the exception's class and the last frame that is of ours (`OUR_CODE`): the file and
    the text of its line, never the line's number, which moves with every commit, so that one fault is one clue whatever job it ends. It is of the time that the job began, which loaded the code. The traceback names our
    files from the repository's root, as every other path of a clue is relative. None for an error with no line of ours, for a fault of the machine (`MemoryError`, `MACHINE_FAULTS`), and for a job that is not of the campaign
    root. A refusal is none and never comes here: `cli.guarded` prints it and returns 1."""
    if isinstance(error, MemoryError) or isinstance(error, OSError) and error.errno in MACHINE_FAULTS:
        return None
    ours = tuple(os.path.join(trees.REPO_ROOT, package, "") for package in OUR_CODE)
    told = traceback.TracebackException.from_exception(error, compact=True)  # what `traceback.format_exception` prints
    last = max((number for number, frame in enumerate(told.stack) if frame.filename.startswith(ours)), default=None)
    if last is None:
        return None
    frame = told.stack[last]
    job = jobs._read(job_path)
    started = job.get("started") or _now()
    name, file = type(error).__name__, os.path.relpath(frame.filename, trees.REPO_ROOT)
    line = _line_that_ran(frame, file, started)
    if line != frame.line:  # Python read the file of now: the evidence has the line of the key instead
        ran = traceback.FrameSummary(frame.filename, frame.lineno, frame.name, line=line)
        told.stack[:] = [ran if each == frame else each for each in told.stack]  # a recursion has the frame many times, and prints the first three
    printed = "".join(told.format()).replace(trees.REPO_ROOT + os.sep, "").splitlines()
    return _program_error(job_path, f"{name} {file} {line}",
                          f"the job {job.get('id')} ({' '.join(job.get('argv') or [])}) ended with an error of the program, {jobs._in_a_line(error)[:MAX_LINE]}, in {file} at {line}",
                          f"Un lavoro di overgear è finito per un errore del programma ({name} in {file}). Non devi fare niente: lo corregge overgear di notte, se può.",
                          started, note, "the error that ended it", traceback=[text[:MAX_LINE] for text in printed[-TRACEBACK_LINES:]])


def base_error(family: str, code_id: str, result: dict, note=print, committed: str | None = None) -> dict | None:
    """The clue of a check that every change of `family` must pass and that ran to its end and failed on the unchanged base (`result`, what `checks.run` gave of it), which is the program in use (`batch` asks for no
    other): the code job `code_id` was refused for it, and so will be every other that has the check. It is of the time that the check ran: a later job is refused by the result that the base keeps.
    `committed` is when the base's commit was made, for firemine's own source: a job of it that waited while the clue was closed runs the code of before the fix, so the clue is of that time."""
    name, ran = result["name"], _written(result["log"])
    return _program_error(result["log"], f"check {name} of {family}",
                          f"the check {name} fails on {family} as it is ({result['why']}), so no change of it can pass: the code job {code_id} was refused",
                          f"Il controllo {name} di {family} non passa nemmeno sul programma com'è adesso, senza modifiche: finché è così overgear non può provare a migliorarlo. Da solo non lo può correggere: "
                          "serve una persona.", min(ran, committed or ran, key=_moment), note, "the run on the unchanged base", exit=result["exit"])


# ------------------------------------------------------------------ the command

def _cmd_check(args) -> int:
    result = check(Campaign.open(paths.campaign_root(), args.slug), firemine_config.load(), args.register)
    for path in result["files"]:
        print(f"file: {path}")
    failed = [item for item in result["not_judged"] if item["asked"] == FAILED]
    if failed:  # the clues of the others are in the register: only this is an error
        print("overgear: " + "; ".join(f"{item['kind']}: {item['why']}" for item in failed), file=sys.stderr)
    return 1 if failed else 0  # a clue is a finding, not a failure


def _cmd_list(args) -> int:
    path = args.register or register_path()
    entries = [entry for entry in (open_clues(path) if args.open else load_register(path)["clues"]) if args.campaign is None or args.campaign in entry["seen"]]
    for entry in entries:
        closed = "" if entry["status"] == OPEN else f" [{entry['closed']['commit'] or entry['closed']['reason'] + '; it holds for ' + holds_for(entry)}]"
        print(f"{line_of(entry, todo=True).removeprefix('clue ')}{closed} (seen in {', '.join(entry['seen'])})")
    print(f"{len(entries)} clue{'' if len(entries) == 1 else 's'} in {path}")
    if any(entry["status"] == OPEN for entry in entries):
        print(WHEN)
    return 0


def _cmd_close(args) -> int:
    """Close the clue and commit its lesson, that file alone. Refused before anything is written while the file has a change that no commit has: it would go into this one. A commit that fails leaves the clue open."""
    refuse_under_executor("clues close")
    path = args.register or register_path()
    adopt._require_clean(args.repo, LESSONS_FILE, "lesson")
    was, lessons = copy.deepcopy(_open_entry(path, args.id)[1]), adopt._committed(args.repo, LESSONS_FILE)
    entry = close(path, args.id, args.commit, args.not_a_defect, args.repo, _now(), print)
    try:
        commit = adopt._commit(args.repo, [LESSONS_FILE], f"docs(overgear): the lesson of clue {entry['id']}")
    except BaseException:
        _open_again(path, was, args.repo, lessons)
        raise
    print(f"closed {entry['id']}: {entry['closed']['commit'] or 'not a defect, ' + entry['closed']['reason'] + ' (it holds for ' + holds_for(entry) + ', and opens again beyond it)'}")
    print(f"lesson: {os.path.join(args.repo, LESSONS_FILE)}")
    print(f"committed: {commit} (local, not pushed)")
    return 0


def _cmd_replay(args) -> int:
    from overgear import cluefix  # here: it stands on this module

    return cluefix.replay(args.register or register_path(), args.id, firemine_config.load())


def _cmd_fix(args) -> int:
    from overgear import cluefix  # here: it stands on this module

    cluefix.fix(args.register or register_path(), args.id, args.driver, args.budget_minutes, args.carry, args.at, args.again)
    return 0


def _cmd_land(args) -> int:
    from overgear import cluefix  # here: it stands on this module

    refuse_under_executor("clues land")
    cluefix.land(args.register or register_path(), args.code_id, args.reviewed, _now())
    return 0


def _cmd_undo(args) -> int:
    from overgear import cluefix  # here: it stands on this module

    refuse_under_executor("clues undo")
    cluefix.undo(args.register or register_path(), args.id, trees.REPO_ROOT, _now())
    return 0


def _cmd_clues(args) -> int:
    return {"check": _cmd_check, "list": _cmd_list, "close": _cmd_close, "replay": _cmd_replay, "fix": _cmd_fix, "land": _cmd_land, "undo": _cmd_undo}[args.clues_command](args)


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "clues", "what the files of a campaign say and nobody compared, and the register of it: check, list, close, replay, fix, land, undo", cli.guarded(_cmd_clues, ERRORS))
    actions = group.add_subparsers(dest="clues_command", metavar="ACTION", required=True)
    text = "make the clues of a campaign and put them into the register (a GPU job of a campaign does it when it ends)"
    check_ = actions.add_parser("check", help=text, description=text)
    check_.add_argument("slug")
    text = "list the clues of the register, each open one with what it stops and what to do with it"
    list_ = actions.add_parser("list", help=text, description=text)
    list_.add_argument("--open", action="store_true", help="only the open ones")
    list_.add_argument("--campaign", metavar="SLUG", help="only the ones that this campaign has seen")
    text = "close an open clue, keep what it taught in " + LESSONS_FILE + " and commit that file"
    close_ = actions.add_parser("close", help=text, description=text)
    close_.add_argument("id", help="the clue, as `clues list` names it")
    how = close_.add_mutually_exclusive_group(required=True)
    how.add_argument("--commit", metavar="SHA", help="the commit that fixed it: in the history of the repository, with a change under tests/, or, for a header key, a log line or a counter that does no harm, the line "
                                                     "that says so in overgear/clues/; refused while the check still raises the clue")
    how.add_argument("--not-a-defect", metavar="WORDS", help="the user's own words why it is no defect (for a machine-figure whose card was only measured again, the new figure); they hold for what was "
                                                             "judged (the same header keys, a gap of the memory no more than 256 MiB larger, the same measurement of the card, the campaigns that had seen it), and the clue opens again for anything beyond it")
    close_.add_argument("--repo", default=trees.REPO_ROOT, help=argparse.SUPPRESS)  # the repository of the commit and of the lessons, for the tests
    text = ("run the check that raised a clue again, with today's code, on the campaigns that saw it, and write nothing (exit code 0: not raised, 4: raised again, 5: not judged, 6: they raise another one of its kind, "
            "which the register does not have)")
    replay_ = actions.add_parser("replay", help=text, description=text)
    replay_.add_argument("id", help="the clue, as `clues list` names it")
    text = "make the code job that corrects firemine's own source for each open clue that one can fix, and one batch of them"
    fix_ = actions.add_parser("fix", help=text, description=text)
    fix_.add_argument("id", nargs="+", help="the clues, as `clues list` names them")
    fix_.add_argument("--driver", choices=drivers.DRIVERS, help="the one driver that makes every attempt of the jobs, and `local` gives Claude no attempt in the batch (default: the configuration's order)")
    fix_.add_argument("--budget-minutes", type=int, default=batch.DEFAULT_BUDGET_MINUTES, metavar="N", help="the time one run of the batch may take (default %(default)d)")
    fix_.add_argument("--carry", metavar="CODE-ID", help="a job of this clue whose change passed on another commit than HEAD: the change is built and checked again on HEAD, with no session")
    fix_.add_argument("--again", metavar="WORDS", help="what who read the change of this clue's job refused in it: that job has failed then, and the new one is told the words and has the change before it")
    fix_.add_argument("--at", help=argparse.SUPPRESS)  # another commit than HEAD, to correct again what was corrected
    text = "commit the change of a code job that passed, close its clue with that commit and commit the lesson"
    land_ = actions.add_parser("land", help=text, description=text)
    land_.add_argument("code_id", metavar="code-id", help="the code job (c31), whose change somebody read (`code diff`)")
    how = land_.add_mutually_exclusive_group(required=True)
    how.add_argument("--reviewed", metavar="WORDS", help="\"<who read the change>: <what they saw>\", kept in the commit: the user, a stronger driver than the one that wrote it, or a fresh session that saw only the change and the clue")
    how.add_argument("--by-review", action="store_true", help="the reader is the fresh session of `scripts/overgear review <code-id>`: refused unless it approved this very change")
    text = "take back the commit by which `clues land` closed a clue, with a commit of its own, and open the clue again"
    undo_ = actions.add_parser("undo", help=text, description=text)
    undo_.add_argument("id", help="the clue, as `clues list` names it")
    for parser in (check_, list_, close_, replay_, fix_, land_, undo_):
        parser.add_argument("--register", help=argparse.SUPPRESS)  # another register than the campaign root's: a check then writes nothing in the dossier
