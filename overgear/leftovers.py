"""`leftovers`: which files on the disk nobody uses any more, and the one function that deletes them. `clean`, its command, lists the builds of the lab that nobody uses and, told the name of that
list, removes it and nothing else.

Two kinds of thing are left over. A **model file** that an upgrade brought (tens of gigabytes): `models` says which of the files it is given may go. overgear deletes one only for a question that named it
and the user's press on that name; `clean` deletes none. A **build**: the tree of a variant or of a code job and what was compiled from it (hundreds of megabytes): `builds` finds those that may go.

**In doubt a thing is in use.** Both functions ask every record that can name a thing. A record that cannot be read, or a registry that is not there, could name any of them, and then nothing is offered.
Days can pass between a list and the yes, so `remove` judges each thing again just before it goes, and says why one stays. No link is followed: what is one, or lies behind one, is never offered (the folder of
the models and the lab may themselves be on another disk, behind a link of his).

*A model file is in use* when its path is in a string of the launcher's registry or of its configuration; when the launcher finds it by itself, and no record names it (the drafter that fits a registered
model, `firemine.dflash2`, and the projector beside one, which reads its pictures); when it is in the state of a campaign that is not over, or in what an upgrade that has not ended took (`UPGRADE_USES`). A
path stands for every part of its model and for the `.part` of a download that was cut, and a folder that the launcher watches for all that is in it. The campaign that an ended upgrade left behind does not
count: a failed install leaves one, and its file is what he may want to delete.

*A build is in use* when its record or its tree is of the last `KEEP_DAYS` days (work in progress is in no record), and when something names it: an exam (its base, its answer), a recipe, the registry, the
configuration, a batch, a bump or a code job that is not over, a campaign that is not over and whose model is still there (`CAMPAIGN_FILES`), the loop of an adopted campaign, which can go on, or the record
of a build that is in use. It is named by its path, or by its id when `variants.load` finds it by that id: an older home, with the record in the home itself and not in `variant/`, is not.

**What stays of a build**: its record, marked `cleaned`, its log, and what its tree changed. The record has the digest of the change, not its text, so `remove` reads it in the tree and writes it first, as
`change.patch` beside the record. A tree that git cannot read (the repository that it was made from is gone) goes only when its change is known without it: the digest is that of the empty text, or that of
the `diff.patch` of one of the job's attempts, which is saved then. The digest is that of the tree that was built: when the record is `cleaned`, or a file of the tree is newer than the record, the tree was made
again since or somebody worked in it, and its change is not known. Such a tree, as any other that git cannot read, is neither offered nor removed.

**A removal can be cut.** The record says that the change is written before the tree goes, and `cleaned` last of all: when the machine goes off in between, what is left of the build is offered again, and the
change of a tree that has lost a part of its files is not read a second time. A tree with a file that is newer than the saved text is no such rest, and is read as any other. When nothing is left, the next
removal or the next list writes `cleaned`. One removal runs at a time (`REMOVE_LOCK`), because a second one would read a tree that is half gone. A list is made and written under the same lock, so that its
name is given once."""

from __future__ import annotations

import contextlib
import fcntl
import glob
import json
import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from firemine import config as firemine_config, dflash2
from overgear import adaptercheck, batch, bumpfile, campaign, choose, cli, code, cookbook, exams, find, fsio, paths, trees, variants
from overgear.common import now as _now

# A build of these last days can be work that no record names yet: the nine `mv-*` variants of 2026-12-22 were in no campaign, batch or code job.
KEEP_DAYS = 7
# An upgrade in one of these states has ended. What it holds in these fields of its `UPGRADE.json` is what it uses until then; its `ask` is not among them, because it names what may go.
ENDED = ("done", "failed", "stopped")
UPGRADE_USES = ("uses", "brought", "files", "reference", "drafter")
# What a build is sure to give back, in % of its size. The lab is on btrfs with `compress=zstd:1`, which presses sources, objects and programs as they are written, and tells only root how far. By the places of
# their extents 21 builds of the lab took 25 % to 42 % of their size on 2026-12-22, and copies of four of them gave back 26 % to 46 % when they were deleted.
BUILD_FREES = 20
# What names builds in the dossier of a campaign, beside its state; the last goes on after the adoption.
CAMPAIGN_FILES = ("arms-input/*.json", "series/*/SERIES.json", "improve/IMPROVE.json")
# The last list that `clean` showed, `{"id": "l<N>", "at", "items"}`, and the lock of a removal and of a list, in the lab root.
CLEAN_FILE = "CLEAN.json"
REMOVE_LOCK = "CLEAN.lock"
_LIST_ID = re.compile(r"l[1-9][0-9]*")
_SEPARATORS = re.compile(r"[\s=,;:'\"]+")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_HOME = re.compile(r"\b(variants|code)/([a-z0-9][a-z0-9.-]*)")


class LeftoversError(ValueError):
    italian = property(str)  # `cli.guarded`: what it says is for the user


ERRORS = (LeftoversError,) + campaign.ERRORS


# ------------------------------------------------------------------ the records

def _unreadable(path: str) -> LeftoversError:
    return LeftoversError(f"non riesco a leggere {path}: finché è così non tolgo niente")


def _unwritable(path: str, error: OSError) -> LeftoversError:
    return LeftoversError(f"non riesco a scrivere {path} ({error.strerror})")


def _read(path: str) -> dict:
    """A record, which is always a JSON object; `LeftoversError` for one that cannot be read."""
    with contextlib.suppress(OSError, ValueError):
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            return data
    raise _unreadable(path)


def _records(root: str, *pattern: str) -> list[tuple[str, dict]]:
    """(its path, what it holds) of every record that `pattern` names under `root`."""
    return [(path, _read(path)) for path in sorted(glob.glob(os.path.join(glob.escape(root), *pattern)))]


def _mtime_ns(path: str) -> int:
    """When a file was written; 0 for one that is not there."""
    try:
        return os.lstat(path).st_mtime_ns
    except OSError:
        return 0


def _strings(value) -> Iterator[str]:
    """Every string of a JSON value, the names of its fields too."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for name, each in value.items():
            yield name
            yield from _strings(each)
    elif isinstance(value, (list, tuple)):
        for each in value:
            yield from _strings(each)


def _followed(text: str) -> Iterator[str]:
    """`text`, and each path that is in it as it is once its links are followed: the whole text, its rest from the first `/` (`--draft-vocab=/m/my words.bin`) and each of its words."""
    yield text
    if "/" in text and "\0" not in text:
        for word in {text, text[text.index("/"):], *_SEPARATORS.split(text)}:
            path = os.path.expanduser(word)
            if os.path.isabs(path) and os.path.realpath(path) != word:
                yield os.path.realpath(path)


def _config() -> dict:
    try:
        return firemine_config.load()
    except firemine_config.ConfigError:
        raise _unreadable(firemine_config.default_config_file(os.environ)) from None


def _registry(config: dict) -> list[dict]:
    """The entries of the launcher's registry. One that is not there is not an empty one: without it every model that is installed would look unused."""
    path = os.path.join(config["data_dir"], "registry.json")
    with contextlib.suppress(OSError, ValueError):
        if os.path.isfile(path):
            return adaptercheck.read_registry(path)
    raise _unreadable(path)


def _launcher(entries: list[dict], config: dict) -> list[tuple[str, Iterable[str]]]:
    """(who, what it names) of each registered model and of the launcher's configuration."""
    return [*((_model_of(entry), _strings(entry)) for entry in entries), ("serve al launcher: è nella sua configurazione", _strings(config))]


def _model_of(entry: dict) -> str:
    return f"serve a «{entry.get('name') or entry['id']}»"


def _campaigns() -> list[tuple[str, str | None, dict]]:
    """(the dossier, the status of its phase `adopt`, its state) of every campaign. It is over when the phase is `done`, which is an adopted campaign, or `skipped`."""
    return [(os.path.dirname(path), ((state.get("phases") or {}).get("adopt") or {}).get("status"), state) for path, state in _records(paths.campaign_root(), "*", "stato.json")]


# ------------------------------------------------------------------ the model files

def _upgrades() -> tuple[set, list[tuple[str, Iterable[str]]]]:
    """(the campaigns that only ended upgrades had, (who, what it uses) of each upgrade that has not ended)."""
    over, taken, users = set(), set(), []
    for path, record in _records(paths.lab_root(), "upgrades", "*", "UPGRADE.json"):
        had = {record.get("slug"), *(record.get("campaigns") or [])}  # the files that it tried before the last one had each a campaign
        if record.get("state") in ENDED:
            over |= had
            continue
        asked = record.get("asked") or {}
        taken |= had | {asked.get("campaign")}  # one that took up the campaign of an earlier upgrade
        users.append((f"serve all'installazione {os.path.basename(os.path.dirname(path))}, che non è finita", _strings([*(record.get(name) for name in UPGRADE_USES), asked.get("path")])))
    return over - taken, users


def _model_users(config: dict) -> list[tuple[str, str]]:
    """(who, all that it names, a string a line) of whatever uses model files."""
    entries = _registry(config)
    users = _launcher(entries, config)
    for entry in entries:
        descriptor = entry.get("descriptor")
        if isinstance(descriptor, dict) and descriptor.get("path"):
            found = glob.glob(os.path.join(glob.escape(os.path.dirname(descriptor["path"])), "mmproj*"))  # the projector of its pictures is taken from beside it
            for look in (dflash2.find, dflash2.find_checkpoint):
                drafter = look(descriptor, config["models_dir"])[0]  # None also when several fit: it takes none of them then
                found += [drafter[name] for name in ("path", "safetensors", "config") if name in drafter] if drafter else []
            users.append((_model_of(entry), found))
    over, upgrades = _upgrades()
    users += upgrades
    users += [(f"serve alla campagna {os.path.basename(dossier)}, che non è finita", _strings(state)) for dossier, status, state in _campaigns()
              if status not in ("done", "skipped") and os.path.basename(dossier) not in over]
    return [(who, "\n".join(spelled for text in texts for spelled in _followed(text))) for who, texts in users]


def _model_user(path: str, users: list[tuple[str, str]], root: str) -> str | None:
    """Who of `users` uses the model file `path`, which is inside `root`; None when nobody does."""
    path, root = os.path.realpath(path), os.path.realpath(root)
    whole = path.removesuffix(".part")
    split = find._PART.search(whole)
    named = [re.escape(whole[:split.start()]) + r"-\d{5}-of-" + re.escape(whole[split.start(2):]) if split else re.escape(whole)]
    folder = os.path.dirname(path)
    while folder.startswith(root + os.sep):
        named.append(f"^{re.escape(folder)}/?$")
        folder = os.path.dirname(folder)
    pattern = re.compile("|".join(named), re.MULTILINE)
    return next((who for who, text in users if pattern.search(text)), None)


def _model(file: dict, root: str) -> dict | None:
    """The item of `file`, `{"path", "bytes", "mtime_ns"}`: the regular file of that size and that time, inside `root` and behind no link that is in it; None for anything else. With no time the download never
    became whole, and the item is what came of it, its `.part`."""
    cut = file["mtime_ns"] is None
    path = file["path"] + ".part" if cut else file["path"]
    if not path.startswith(root + os.sep) or os.path.realpath(path) != os.path.realpath(root) + path[len(root):]:
        return None
    try:
        facts = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(facts.st_mode) or not cut and (facts.st_size, facts.st_mtime_ns) != (file["bytes"], file["mtime_ns"]):
        return None
    return {"kind": "model", "path": path, "bytes": facts.st_size, "mtime_ns": facts.st_mtime_ns}


def models(files: list, config: dict) -> list[dict]:
    """Those of `files` that may go, as items `{"kind": "model", "path", "bytes", "mtime_ns"}`, each once and in their order. `files` is `[{"path", "bytes", "mtime_ns"}]`, what an upgrade says that it brought: a file that is not in it is
    never offered, and neither is one that is another file by now (its size or its time). `mtime_ns` None is a download that never became whole: its `.part` is offered. Empty while a record that could name one of them
    cannot be read."""
    try:
        users = _model_users(config)
    except LeftoversError:
        return []
    root = os.path.abspath(config["models_dir"])
    found = {}
    for file in files:
        item = _model(file, root)
        if item and not _model_user(item["path"], users, root):
            found.setdefault(item["path"], item)
    return list(found.values())


# ------------------------------------------------------------------ the builds

@dataclass(frozen=True)
class _Home:
    """The home of a build, `<lab>/variants/<id>` or `<lab>/code/c<N>`, with its record: `variant/VARIANT.json`, or the `VARIANT.json` of the home itself for one from before the two layouts became one."""
    path: str
    record: str
    data: dict
    mtime_ns: int

    @property
    def id(self) -> str:
        return os.path.basename(self.path)

    @property
    def tree(self) -> str:
        return os.path.join(self.path, "tree")

    @property
    def change(self) -> str:
        return os.path.join(os.path.dirname(self.record), variants.CHANGE_FILE)

    def goes(self) -> list[str]:
        """The folders that a removal takes: the tree and the builds that are there, and are no links."""
        return [path for path in (self.tree, os.path.join(self.path, "build"), os.path.join(self.path, "variant", "build")) if os.path.isdir(path) and not os.path.islink(path)]

    def worked_ns(self) -> int:
        """When somebody last worked in it. A tree is made before its build has a record: one that is newer than the record is being built again."""
        return max(self.mtime_ns, _mtime_ns(os.path.join(self.tree, ".git")))

    def written_after(self, ns: int) -> bool:
        """Whether a file of its tree is newer than the time `ns`: the tree was made again since, or somebody worked in it. The link to the repository says nothing of that (it is written again when the repository
        moves), nor does what Python compiles for itself."""
        for folder, folders, names in os.walk(self.tree):
            folders[:] = [name for name in folders if name != "__pycache__"]
            if any(name != ".git" and _mtime_ns(os.path.join(folder, name)) > ns for name in names):
                return True
        return False

    def base_commit(self) -> str:
        """The commit that its tree was made at; `trees.TreeError` when git cannot say what the tree changed over it."""
        commit = (self.data.get("tree") or {}).get("base_commit")
        if not commit:
            raise trees.TreeError(f"{self.record} does not say what {self.tree} was made at")
        trees.check_tree(self.tree, commit)
        return commit

    def known_change(self) -> str | None:
        """What its tree changes, told without git: the empty text, or that of an attempt of the job, whichever has the digest of the record. None when neither has it, and when the tree is not the one that was
        built, or not as it was then."""
        if self.data.get("cleaned") or self.written_after(self.mtime_ns):
            return None
        texts = [""]
        for path in glob.glob(os.path.join(glob.escape(self.path), "attempts", "*", "diff.patch")):
            with contextlib.suppress(OSError), open(path, encoding="utf-8", errors="surrogateescape", newline="") as handle:
                texts.append(handle.read())
        return next((text for text in texts if code._digest(text) == self.data.get("diff_sha256")), None)

    def read_change(self) -> str:
        """What its tree changes over its base commit. Of a tree that git cannot read it is the `known_change`, and `trees.TreeError` when there is none."""
        try:
            commit = self.base_commit()
        except trees.TreeError:
            if (known := self.known_change()) is None:
                raise
            return known
        return trees.diff(self.tree, commit)

    def begun(self) -> bool:
        """Whether a removal was cut here: the record has its `change`, and is not `cleaned` yet."""
        return "change" in self.data and not self.data.get("cleaned")

    def saved(self) -> bool:
        """Whether that removal has written what the tree changed, and what is there now is what it left of that tree."""
        return self.begun() and bool(self.data["change"]) and not self.written_after(_mtime_ns(self.change))

    def removable(self) -> bool:
        """Whether there is something to take, and its change is saved or can be."""
        goes = self.goes()
        if self.tree in goes and not self.saved():
            try:
                self.base_commit()
            except trees.TreeError:
                return self.known_change() is not None
        return bool(goes)

    def item(self) -> dict:
        return {"kind": "build", "path": self.path, "bytes": _size(self.goes()), "mtime_ns": self.mtime_ns}


def _size(folders: list[str]) -> int:
    """The bytes of the files in `folders`; one file with two names is counted once."""
    sizes = {}
    for folder in folders:
        for root, _, names in os.walk(folder):
            for name in names:
                with contextlib.suppress(FileNotFoundError):
                    facts = os.lstat(os.path.join(root, name))
                    sizes[facts.st_dev, facts.st_ino] = facts.st_size
    return sum(sizes.values())


def frees(items: list) -> int:
    """The bytes that the disk is sure to get back when these items of `models` and `builds` go: all those of a model file, whose weights cannot be pressed, and `BUILD_FREES` % of the size of a build."""
    return sum(item["bytes"] if item["kind"] == "model" else item["bytes"] * BUILD_FREES // 100 for item in items)


def there(items: list, config: dict) -> list[dict]:
    """Those of these items of which something is still on the disk, whoever uses it: the model file itself, and not another one in its place; a folder of the build that a removal takes."""
    root = os.path.abspath(config["models_dir"])
    return [item for item in items if (_model(item, root) if item["kind"] == "model" else _Home(item["path"], "", {}, 0).goes())]


def _homes() -> list[_Home]:
    """Every home that has a record: the variants by name, then the code jobs by number. One whose record cannot be read is none: it stays."""
    homes = []
    for place, name_of, order in (("variants", variants.VARIANT_ID, str), ("code", variants._CODE_ID, lambda name: (len(name), name))):
        folder = os.path.join(paths.lab_root(), place)
        for name in sorted(filter(name_of.fullmatch, os.listdir(folder) if os.path.isdir(folder) else []), key=order):
            home = os.path.join(folder, name)
            inside = os.path.join(home, "variant")
            if os.path.islink(home) or os.path.islink(inside):
                continue
            record = os.path.join(inside if os.path.lexists(os.path.join(inside, "VARIANT.json")) else home, "VARIANT.json")
            with contextlib.suppress(LeftoversError, OSError):
                homes.append(_Home(home, record, _read(record), os.lstat(record).st_mtime_ns))
    return homes


class _Names:
    """Who names a build: by the path of its home, or by its id."""

    def __init__(self, users: Iterable[tuple[str, Iterable[str]]]):
        self.homes, self.words = {}, {}
        for who, texts in users:
            self.add(who, texts)

    def add(self, who: str, texts: Iterable[str]) -> None:
        for text in texts:
            for spelled in _followed(text):
                for place, name in _HOME.findall(spelled):
                    for each in (name, name.rstrip(".-")):  # a path at the end of a sentence
                        self.homes.setdefault((place, each), who)
            for word in _WORD.findall(text):
                for each in (word, word.rstrip("._-")):
                    self.words.setdefault(each, who)

    def user(self, home: _Home) -> str | None:
        found = self.homes.get((os.path.basename(os.path.dirname(home.path)), home.id))
        return found or (self.words.get(home.id) if home.record == os.path.join(home.path, "variant", "VARIANT.json") else None)


def _model_is_there(state: dict) -> bool:
    """Whether a file of the campaign's model is on the disk; True for a state that names none."""
    known = state.get("invariants") or {}
    files = [entry.get("path") for entry in known.get("files") or []] or [known.get("model") or state.get("model_path")]
    return any(path is None or os.path.exists(path) for path in files)


def _build_users(config: dict) -> list[tuple[str, Iterable[str]]]:
    """(who, what it names) of whatever uses builds."""
    users = _launcher(_registry(config), config)
    for path, recipe in _records(os.path.join(trees.REPO_ROOT, cookbook.RECIPES_DIR), "*.json"):
        users.append((f"serve alla ricetta {os.path.basename(path)[:-len('.json')]}", _strings(recipe)))
    for path, record in _records(batch.batch_root(), "*", "BATCH.json"):
        if record.get("state") != "done":
            users.append((f"serve al gruppo di prove {os.path.basename(os.path.dirname(path))}, che non è finito", _strings(record)))
    for path, record in _records(bumpfile.bumps_root(), "*", bumpfile.BUMP_FILE):
        if record.get("state") not in ("adopted", "failed", "undone"):
            users.append((f"serve al cambio di motore {os.path.basename(os.path.dirname(path))}, che non è finito", _strings(record)))
    for path, job in _records(code.code_root(), "*", code.JOB_FILE):
        if job.get("state") not in batch.FINISHED:
            base = [code.base_variant_id(job["tree"], job.get("flavour"))] if isinstance(job.get("tree"), dict) else []  # the batch that takes the job will load it, and no record says so yet
            users.append((f"serve al lavoro {os.path.basename(os.path.dirname(path))}, che non è finito", [*_strings(job), *base]))
    for dossier, status, state in _campaigns():
        slug = os.path.basename(dossier)
        if status == "done":
            who, own, names = f"serve alle prove di {slug}, che possono andare avanti", [], CAMPAIGN_FILES[-1:]
        elif status != "skipped" and _model_is_there(state):
            who, own, names = f"serve alla campagna {slug}, che non è finita", _strings(state), CAMPAIGN_FILES
        else:
            continue
        users.append((who, [*own, *(text for name in names for _, record in _records(dossier, name) for text in _strings(record))]))
    for path in glob.glob(os.path.join(glob.escape(exams.EXAMS_DIR), "*.json")):  # the file of an exam has its id for a name: one that cannot be read keeps its variants too
        name = os.path.basename(path)[:-len(".json")]
        users.append((f"serve all'esame {name}", exams.variant_ids({"id": name})))
    return users


def _in_use(homes: list[_Home], now: float, config: dict) -> dict[str, str]:
    """{home: who uses it} of those of `homes` that are in use. What the record of one names is in use too (a variant made by hand can run the binary of another)."""
    names = _Names(_build_users(config))
    since = int((now - KEEP_DAYS * 24 * 3600) * 1e9)
    used, left = {}, homes
    while True:
        found = {}
        for home in left:
            if home.worked_ns() > since:
                found[home.path] = f"ha meno di {KEEP_DAYS} giorni"
            elif os.path.dirname(home.path) == code.code_root() and not os.path.isfile(os.path.join(home.path, code.JOB_FILE)):
                found[home.path] = "non trovo il lavoro che l'ha fatta"
            elif who := names.user(home):
                found[home.path] = who
        if not found:
            return used
        used |= found
        for home in left:
            if home.path in found:
                names.add(f"serve a {home.id}, che è in uso", _strings(home.data))
        left = [home for home in left if home.path not in found]


def _unused(now: float, config: dict) -> list[dict]:
    """The items of `builds`; `LeftoversError` for a record that cannot be read."""
    homes = _homes()
    used = _in_use(homes, now, config)
    return [home.item() for home in homes if home.path not in used and home.removable()]


def builds(now: float) -> list[dict]:
    """The builds of the lab that may go at the time `now` (seconds of the epoch), as items `{"kind": "build", "path", "bytes", "mtime_ns"}`: the home, the bytes of what goes (its tree and its build), and the time of its record.
    Empty while a record that could name one of them cannot be read."""
    try:
        return _unused(now, _config())
    except LeftoversError:
        return []


# ------------------------------------------------------------------ the removal

@contextlib.contextmanager
def _one_removal() -> Iterator[None]:
    """One removal at a time, of any process: a second one waits here, and then judges what the first has left. A list that is made waits here too. Each of them first writes the
    end of the removals that were cut (`_end_cut_removals`)."""
    path = os.path.join(paths.lab_root(), REMOVE_LOCK)
    try:
        os.makedirs(paths.lab_root(), exist_ok=True)
        handle = open(path, "a", encoding="utf-8")
    except OSError as error:
        raise _unwritable(path, error) from None
    with handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        _end_cut_removals()
        yield


def _end_cut_removals() -> None:
    """Writes `cleaned` in the records of the builds of which a removal that was cut had taken everything."""
    for home in _homes():
        if home.begun() and not home.goes():
            with contextlib.suppress(OSError):  # the next one tries again
                _write_record(home, {**home.data, "cleaned": _now()})


def _remove_model(item: dict, config: dict) -> str | None:
    root = os.path.abspath(config["models_dir"])
    users = _model_users(config)
    if _model(item, root) != {name: item[name] for name in ("kind", "path", "bytes", "mtime_ns")}:
        return "non è più il file della lista"
    if who := _model_user(item["path"], users, root):
        return who
    os.unlink(item["path"])
    folder = os.path.dirname(item["path"])
    with contextlib.suppress(OSError):  # the first one that is not empty ends it
        while folder.startswith(root + os.sep):
            os.rmdir(folder)
            folder = os.path.dirname(folder)
    return None


def _write_change(path: str, text: str) -> None:
    """The text of a change, whole or not at all, byte for byte (`trees.run_exact`)."""
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".change.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8", "surrogateescape"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _write_record(home: _Home, record: dict) -> None:
    """Writes the record and gives it back its time, which is the build's: a list that named the build still does when the machine goes off half way."""
    fsio.write_json(home.record, record)
    os.utime(home.record, ns=(home.mtime_ns, home.mtime_ns))


def _remove_tree(home: _Home, record: dict) -> str | None:
    """Writes what the tree changed, and `record`, which says so; then removes the tree. The reason when the tree stays."""
    change = None
    if not home.saved():
        try:
            change = home.read_change()
        except trees.TreeError:
            return "non riesco a leggere che cosa cambiava"
        _write_change(home.change, change)
        _write_record(home, record)
    try:
        trees.remove_tree(home.tree)
    except trees.TreeError:
        with contextlib.suppress(trees.TreeError):
            if change is not None and home.read_change() == change:
                _write_record(home, home.data)  # the next removal can read it again, and what somebody changes in it from now on
        return "i suoi sorgenti non si lasciano togliere"
    return None


def _remove_build(item: dict, config: dict) -> str | None:
    homes = _homes()
    if who := _in_use(homes, time.time(), config).get(item["path"]):
        return who
    home = next((home for home in homes if home.path == item["path"]), None)
    goes = home.goes() if home else []
    if not goes:
        return "non c'è più niente da togliere"
    if home.mtime_ns != item["mtime_ns"]:
        return "è stata rifatta dopo la lista"
    record = {**home.data, "change": variants.CHANGE_FILE if home.tree in goes else home.data.get("change"), "cleaned": None}
    if home.tree not in goes:
        _write_record(home, record)  # as `_remove_tree` does after the change: the record says that a removal has begun before a file goes
    elif why := _remove_tree(home, record):
        return why
    for folder in goes:
        if folder != home.tree:
            shutil.rmtree(folder)
    _write_record(home, {**record, "cleaned": _now()})
    return None


def remove(items: list, config: dict) -> tuple[list, list]:
    """Deletes the `items` of `models` and `builds`: (the removed ones, the kept ones, each with `why`, words for the user). Each is judged again just before it goes: what came into use since the list, or is another
    file or another build by now, stays. The folder of a model goes with its last file, when nothing at all is left in it; of a build the record and the log stay, and its change (the module's text says how)."""
    removed, kept = [], []
    for item in items:
        act = {"model": _remove_model, "build": _remove_build}.get(item["kind"])
        try:
            with _one_removal():
                why = act(item, config) if act else "non so che cosa sia"
        except LeftoversError as error:
            why = str(error)
        except OSError as error:
            why = f"non ci sono riuscito ({error.strerror})"
        if why:
            kept.append({**item, "why": why})
        else:
            removed.append(item)
    return removed, kept


# ------------------------------------------------------------------ the command

def _shown() -> dict:
    """The last list that `clean` showed; the list `l0`, which nobody can name, when there is none that can be read."""
    with contextlib.suppress(LeftoversError):
        found = _read(os.path.join(paths.lab_root(), CLEAN_FILE))
        if isinstance(found.get("id"), str) and _LIST_ID.fullmatch(found["id"]) and isinstance(found.get("items"), list):
            return found
    return {"id": "l0", "items": []}


def _keep_list(found: dict) -> None:
    """Writes `found` as the last list. The caller has held the lock since before it read `_shown`: so a number is used once, and a yes to an older list is never one to a newer."""
    path = os.path.join(paths.lab_root(), CLEAN_FILE)
    try:
        fsio.write_json(path, found)
    except OSError as error:
        raise _unwritable(path, error) from None


def _list_builds() -> None:
    with _one_removal():  # nothing goes while the list is made, and nobody else takes its number
        items = _unused(time.time(), _config())
        name = f"l{int(_shown()['id'][1:]) + 1}"
        _keep_list({"id": name, "at": _now(), "items": items})
    if not items:
        print("Non c'è niente da togliere.")
        return
    print(f"Prove di più di {KEEP_DAYS} giorni fa che nessuno usa:")
    for item in items:
        print(f"  {item['path']}: {choose._gb(item['bytes'])}")
    print(f"In tutto {len(items)} cartell{'a' if len(items) == 1 else 'e'}, {choose._gb(sum(item['bytes'] for item in items))}. Di ognuna resta scritto che cosa cambiava.")
    print(f"next: scripts/overgear clean --yes {name}")


def _remove_list(name: str) -> None:
    shown = _shown()
    if name != shown["id"] or not _LIST_ID.fullmatch(name):
        raise LeftoversError("la lista è cambiata: guarda quella nuova con clean")
    config, gone, stay = _config(), [], []
    for item in shown["items"]:
        if item["kind"] != "build":  # no model file is `clean`'s to delete, whatever the list says
            continue
        removed, kept = remove([item], config)
        gone += removed
        stay += kept
        print(f"Resta {item['path']}: {kept[0]['why']}" if kept else f"Tolta {item['path']}: {choose._gb(item['bytes'])}", flush=True)
    print(f"Ho liberato {choose._gb(sum(item['bytes'] for item in gone))}." if gone else "Non ho tolto niente.")
    with _one_removal():
        if _shown()["id"] == name:  # a list that was shown during the removal is the last one now
            _keep_list({**shown, "items": stay})


def _cmd_clean(args) -> int:
    campaign.refuse_under_executor("clean")
    if args.yes is None:
        _list_builds()
    else:
        _remove_list(args.yes)
    return 0


def register(subparsers) -> None:
    parser = cli.add_command(subparsers, "clean", "list the builds of the lab that nobody uses, or remove the list that was shown", cli.guarded(_cmd_clean, ERRORS))
    parser.add_argument("--yes", metavar="ID", help="remove the builds of the list ID (l<N>), the last that `clean` printed, and no other")
