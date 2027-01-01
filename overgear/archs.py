"""`arch`: an engine for a model that none reads. One job `a<N>` for a repository takes it, in eight steps, from what its maker published to a file that runs on this machine with `llama-fm`, the llama.cpp family whose
general graph is steered by keys of the file. `<lab>/archs/a<N>/ARCH.json` says how far it came, and `SAYS` has every sentence that the user reads about it.

| Step | What it does | It waits when |
|---|---|---|
| `look` | reads the configuration, the words, and the names and shapes of the weights: is all of it made of parts that the general graph knows? | the memory is of a new kind, or two parts are unknown |
| `maker` | runs the reference on two tiny models in a closed box: the maker's own program, once the user has said yes (`consent`), or the official class | neither runs |
| `table` | looks for the table that steers graph and converter: a program tries values; what it does not find is asked to the brain, a value or the body of the one part that is missing | the judge says that the numbers are others, or that part is right and not in the engine yet (`land`), or the table does not fit the real sizes (`misfits`), which is known before anything large is downloaded |
| `text` | compares the tokens of whole texts, and the prompt | one differs |
| `weights` | brings the maker's weights, and his words and his program beside them | no file of the model fits this machine, or the disk has no room for all that is made of them |
| `cut` | the judge again, on the first layers of the real weights | the numbers are others |
| `file` | converts the weights and makes the smaller file | the disk has no room |
| `card` | asks that file, on the card, how much known texts surprise it | they surprise it too much |

**What was tried is not tried again.** A step keeps the digest of each thing that it read (`READS`), and one that waits also of what could end it otherwise (`WAITS_ON`). It stands as long as these are what they were: a job that
waits can be run every day, and does nothing until the general file, the judge, the programs that write a table or read the words, the brain, the library or the repository has changed. A step that a stop or a power-off cut, one that failed, and one that waits for something that
no digest can see coming (room on the disk, a larger machine, a program that is not installed) keep none, and the next run makes them again.

**A part of its own** that the judge found right enters the engine by a command of its own, `arch land` (`land`): it changes what every written model runs on, and a pause of the upgrade must not cut it. `run` ends before it and goes
on after it, and the next model of the same kind finds the part there.

**What leaves the disk** is what was made for the next step alone, the weights in one file, once the card has judged the smaller one. What came from the maker and the file stay: `brought` names them, those that were not here before,
so that an upgrade can offer them to the user.

The work itself is done by other modules (`TOOLS_OF`), and a test gives its own `tools`. Nothing here runs a stranger's program outside the judge's box, and nothing sends anything out."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import functools
import glob
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import time
import traceback
from collections.abc import Callable, Iterator

from firemine import cli as firemine_cli, config as firemine_config
from overgear import archfile, campaign, choose, cli, drivers, find, fsio, hf, jobs, paths, prscout, trees
from overgear.common import now as _now
from overgear.judge import fill as filler

STEPS = ("look", "maker", "table", "text", "weights", "cut", "file", "card")
STATES = ("running", "asks", "waits", "ready", "failed")
# The exit code of `arch run` for each state that a run can end in; 0 too when the step of `--until` is made.
CODES = {"ready": 0, "failed": 1, "waits": 3, "asks": 4}
EXIT_CODES = "Exit codes: 0 the engine is ready, or the step of --until is made; 1 an error; 3 the job waits; 4 it asks the user."

ARCHS_DIR, ARCH_FILE, WORK_DIR, JOURNAL_FILE = "archs", "ARCH.json", "work", "DIARIO.md"
CONSENT_FILE, RUN_LOCK, NEW_LOCK = "CONSENT.json", "RUN.lock", "NEW.lock"
_ID = re.compile(r"a[1-9][0-9]*")

# What each step reads, by the names of `_Run._now`: a step that is done stands while these are the same. `cut`, `file` and `weights` read no engine: a file that is made outlives the weights, which he may have let go, and the
# engine of another day is judged by the steps that need none. The file holds what the maker's configuration and his words say, too.
READS = {"look": ("repository",), "maker": ("model", "consent", "library", "judge"), "table": ("model", "maker", "general", "engine", "judge"), "text": ("words", "table", "engine", "judge"),
         "weights": ("model", "words", "weights", "size"), "cut": ("model", "weights", "vocabulary"), "file": ("model", "words", "weights", "vocabulary", "quant"), "card": ("file", "engine")}
# What a step that waits reads besides.
WAITS_ON = {"look": ("general",), "maker": ("release",), "table": ("brain", "programs"), "text": ("programs",), "weights": (), "cut": ("maker", "engine", "judge", "programs"), "file": (), "card": ("judge",)}

SAYS = {
    "running": "Nessun motore sa ancora leggere «%s»: lo sto scrivendo io (parte %d di %d).",
    "known": "È fatto di pezzi che conosco.",
    "unknown": "Ha un pezzo che non conosco: provo a scriverlo.",
    "public": "Qualcuno lo sta già scrivendo in pubblico, ma non uso il codice di estranei.",
    "lands": "Il pezzo che mancava è giusto: lo aggiungo al motore.",
    "doubt": "Una riga delle istruzioni di «%s» non è chiara: decide la prova sul testo.",
    "question": "Per controllare «%s» devo eseguire il programma Python di chi l'ha fatto, chiuso in una scatola senza rete e senza i tuoi file. Posso?",
    # what a step has made
    "program": "Ho fatto girare il programma di chi l'ha fatto su due modelli piccolissimi: so quali numeri deve dare.",
    "class": "Ho fatto girare la versione ufficiale del suo programma su due modelli piccolissimi: so quali numeri deve dare.",
    "right": "Il motore scritto qui dà gli stessi numeri.",
    "read": "Legge le parole come le legge chi l'ha fatto.",
    "weights": "Ho i file di chi l'ha fatto (%s).",
    "layers": "Anche i primi strati del modello vero danno gli stessi numeri.",
    "file": "Ho preparato il file per questo PC (%s, %s).",
    "card": "Sulla scheda video legge bene i testi di prova.",
    "ready": "Ho scritto io la parte che mancava: i numeri sono quelli del programma di chi l'ha fatto.",
    # what it waits for
    "memory": "%s ha una memoria di tipo nuovo, che non so scrivere: aspetto il motore ufficiale e riprovo ogni giorno.",
    "no reference": "Non ho un programma con cui controllare i numeri di «%s»: aspetto il motore ufficiale e riprovo ogni giorno.",
    "wrong layer": "Il motore scritto qui per «%s» non è ancora giusto: i numeri si separano allo strato %d. Non lo installo; riprendo da lì.",
    "wrong numbers": "Il motore scritto qui per «%s» non è ancora giusto: i numeri non sono quelli del programma di chi l'ha fatto. Non lo installo; riprendo da lì.",
    "no numbers": "Il motore scritto qui per «%s» non parte ancora. Non lo installo; riprendo da lì.",
    "real sizes": "Il motore scritto qui per «%s» dà i numeri giusti sui modelli piccoli, ma non torna con le misure di quello vero: non lo scarico.",
    "piece": "Il pezzo che ho scritto per «%s» non va d'accordo con quelli che c'erano: non lo installo.",
    "words": "Il motore scritto qui legge le parole di «%s» in modo diverso da chi l'ha fatto: non lo installo.",
    "surprised": "Con il motore scritto qui «%s» legge male i testi di prova: non lo installo.",
    "too large": "Per questo PC «%s» è troppo grande con così tanto contesto, anche nel file più piccolo che so preparare: chiedilo con un contesto più corto.",
    "no such file": "Non so preparare «%s» in %s: chiedilo senza dire quanto comprimerlo, e scelgo io.",
    "room": "Per «%s» mancano %s sul disco: aspetto che si liberino.",
    "not measured": "Per «%s» non scarico ancora niente: aspetto che su questa scheda si misuri come si leggono i testi di prova, senza cui il file non si può giudicare.",
    "programs": "Aspetto che siano installati i programmi che servono a scrivere un motore.",
    "failed": "Qualcosa non è riuscito mentre scrivevo il motore per «%s»: ci riprovo.",
}

# The functions that do the work of the steps, and the module of each.
TOOLS_OF = {"archjudge": "environment engine prepare verdict seal", "archtable": "read_source look search keys on_the_real_names misfits", "archfile": "measured need quant_for text weights cut whole smaller card", "archbrain": "Brain values key block land"}


class ArchError(ValueError):
    pass


ERRORS = (ArchError,) + find.ERRORS


class Tools:
    """What the steps call. A function of `TOOLS_OF` is looked up when it is called: `archbrain` asks this module for its ready jobs (`every`), and would import it in a circle."""

    def __getattr__(self, name: str):
        module = next((module for module, names in TOOLS_OF.items() if name in names.split()), None)
        if module is None:
            raise AttributeError(name)
        return getattr(importlib.import_module("overgear." + module), name)

    def install(self, release: str) -> None:
        """Put an official release of the library beside the newest one, in the judge's environment. ArchError with the last line of the script when it cannot be had."""
        done = subprocess.run([os.path.join(trees.SCRIPTS, "build-arch-env.sh"), "--transformers", release], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        if done.returncode:
            raise ArchError("transformers %s is not installed: %s" % (release, (done.stdout.strip() or "exit code %d" % done.returncode).splitlines()[-1]))

    def public(self, model_type: str, name: str) -> bool:
        """Whether the title of an open pull request of llama.cpp has the name of this model. It is read and never fetched (`overgear.prscout`); False when the site does not say."""
        words = "|".join("[^a-z0-9]*".join(re.findall("[a-z0-9]+", word.lower())) for word in (model_type, name))
        try:
            found = prscout.read(prscout.run("llama-next", architectures=[model_type], model_names=[name], detail=1, note=lambda line: None))
        except (*prscout.ERRORS, OSError):
            return False
        return any(request["state"] == "open" and re.search("(?<![a-z0-9])(?:%s)(?![a-z0-9])" % words, request["title"].lower()) for request in found["candidates"])


TOOLS = Tools()


def _read(path: str):
    """The document of a JSON file, None when there is no such file; ArchError for one that cannot be read."""
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise ArchError("cannot read %s: %s; move it away, and what it held is made again" % (path, getattr(error, "strerror", None) or error)) from None


def _content(path: str) -> str | None:
    """The sha256 of a file, None when it is not there."""
    try:
        with open(path, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except FileNotFoundError:
        return None


@contextlib.contextmanager
def _locked(path: str, busy: str | None = None) -> Iterator[None]:
    """Hold the lock file `path` for the body of the `with`; the system lets it go however the process ends. ArchError with `busy` when another process has it, without `busy` wait for it."""
    with open(path, "a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (fcntl.LOCK_NB if busy else 0))
        except BlockingIOError:
            raise ArchError(busy) from None
        yield


# ------------------------------------------------------------------ the jobs

def archs_root() -> str:
    return os.path.join(paths.lab_root(), ARCHS_DIR)


class Arch:
    """The job `a<N>`: its record, its diary, the lock of its run, and `work`, the folder where the tools leave what they find. The record is not in `work`: no program that may write there can change it."""

    def __init__(self, directory: str):
        self.dir, self.id, self.work = directory, os.path.basename(directory), os.path.join(directory, WORK_DIR)

    @classmethod
    def open(cls, arch_id: str) -> Arch:
        found = cls(os.path.join(archs_root(), arch_id))
        if not _ID.fullmatch(arch_id) or not os.path.isfile(os.path.join(found.dir, ARCH_FILE)):
            raise ArchError("no engine %r is being written; `scripts/overgear arch show` lists those that are" % arch_id)
        return found

    def read(self) -> dict:
        return _read(os.path.join(self.dir, ARCH_FILE))

    def write(self, doc: dict) -> None:
        fsio.write_json(os.path.join(self.dir, ARCH_FILE), doc)

    @property
    def diary(self) -> str:
        return os.path.join(self.dir, JOURNAL_FILE)

    def journal(self, kind: str, text: str) -> None:
        """Append `## <ISO time> <kind>` and `text` to `DIARIO.md`: what a programmer needs and the user does not read."""
        with open(self.diary, "a", encoding="utf-8") as stream:
            stream.write("## %s %s\n%s\n" % (_now(), kind, text.rstrip("\n")))

    def only_one(self) -> contextlib.AbstractContextManager:
        return _locked(os.path.join(self.dir, RUN_LOCK), "%s is being made by another process; `scripts/overgear arch show %s` says how far it is" % (self.id, self.id))

    def source(self) -> dict | None:
        """What the look read of the repository, `SOURCE.json`; None before it."""
        return _read(os.path.join(self.work, "SOURCE.json"))

    def uses(self, config: dict) -> list[str]:
        """The files of the model that the job needs, whoever brought them and where they are or will be: the maker's, [] before the look, and its own once the quantization is known."""
        doc, source = self.read(), self.source()
        return [*(_published(source, doc["repo"], config) if source else []), *([_file(doc, config)] if doc["quant"] else [])]


def _kind(path: str) -> str:
    """What a file of the repository is for: `weights`, `model` (the configuration and the program) or `words` (what cuts a text into tokens and writes the prompt)."""
    return "weights" if path.endswith(".safetensors") else "model" if path == "config.json" or path.endswith(".py") else "words"


def _published(source: dict, repo: str, config: dict) -> list[str]:
    """Where the maker's files go, his weights and what is read beside them: where every download goes."""
    return [find._local(config, repo, file["path"]) for file in source["files"]]


def _file(doc: dict, config: dict) -> str:
    """Where the file of a job goes, beside the maker's."""
    return find._local(config, doc["repo"], "%s-%s.gguf" % (name_of(doc["repo"]), doc["quant"]))


def every() -> list[Arch]:
    """The jobs that there are, the first one first."""
    names = [os.path.basename(os.path.dirname(path)) for path in glob.glob(os.path.join(glob.escape(archs_root()), "*", ARCH_FILE))]
    return [Arch.open(name) for name in sorted(filter(_ID.fullmatch, names), key=lambda name: int(name[1:]))]


def make(repo: str) -> Arch:
    """The job of a repository: the one that there is, else a new one in which nothing is made. ArchError for what is not the id of a repository."""
    if not hf.REPOSITORY.fullmatch(repo):
        raise ArchError("%r is not the id of a repository; write it as the site does, <owner>/<name>" % repo)
    os.makedirs(archs_root(), exist_ok=True)
    with _locked(os.path.join(archs_root(), NEW_LOCK)):
        known = next((arch for arch in every() if arch.read()["repo"].lower() == repo.lower()), None)
        if known:
            return known
        arch = Arch(os.path.join(archs_root(), "a%d" % (1 + max((int(name[1:]) for name in os.listdir(archs_root()) if _ID.fullmatch(name)), default=0))))
        os.makedirs(arch.work)
        doc = {"id": arch.id, "repo": repo, "state": "running", "says": "", "why": "", "steps": [{"name": name, "state": "open", "says": "", "why": "", "at": None, "inputs": {}, "seconds": None} for name in STEPS],
               "way": None, "part": None, "reference": None, "library": None, "file": None, "quant": None, "context": None, "brought": [], "asked": [], "tried": {}, "needed": None}
        arch.write({**doc, "says": doing(doc, STEPS[0])})
        return arch


def official_class(env, config: dict) -> str | None:
    """The class that a release of the library has for a model, by its `model_type`. The small models of the judge are the text model alone, which has a type of its own where it stands inside another."""
    kind = filler.text_of(config).get("model_type")
    return env.classes.get(kind) if isinstance(kind, str) else None


def as_its_class_reads_it(work: str, maker: str) -> dict:
    """The configuration of the real model as the converter reads it: the maker's file in `work`, over what his class adds. `defaults` of TABLE.json was read on a small model, so of what was made smaller there the value of before
    counts, which the judge wrote down in the folder `maker` (`changed` of tiny.json, `[before, after]`)."""
    shrunk = {key: before for key, (before, _) in _read(os.path.join(maker, "asis", "tiny.json"))["changed"].items()
              if not key.startswith("rope_") and not isinstance(before, str)}  # the rotation has two spellings, and the file's is the one; a text is why a value was refused
    return {**_read(os.path.join(work, "TABLE.json"))["defaults"], **shrunk, **_read(os.path.join(work, "config.json"))}


def consent() -> dict | None:
    """The user's standing yes to the makers' programs in the closed box, `{"answer": "always", "upgrade", "ask", "at"}`; None until he has given it. `overgear.upgradearch` writes it, from his press, and no command does."""
    return _read(os.path.join(archs_root(), CONSENT_FILE))


def name_of(repo: str) -> str:
    """The name of a model as the user reads it."""
    return repo.split("/", 1)[1]


def _due(doc: dict) -> bool:
    """Whether the job has a part that is right and not in the engine yet."""
    return doc["part"] is not None and not doc["part"]["landed"]


def doing(doc: dict, name: str) -> str:
    """What the user reads while the step `name` is made: which one it is, what the look found or that the missing part goes into the engine now, and the doubt that is left once the table is right."""
    look, number = doc["steps"][0], STEPS.index(name)
    return " ".join([SAYS["running"] % (name_of(doc["repo"]), number + 1, len(STEPS)),
                     *([SAYS["lands"]] if name == "table" and _due(doc) else [look["says"]] if number and look["state"] == "done" else []),
                     *([SAYS["doubt"] % name_of(doc["repo"])] if number > STEPS.index("table") and any(key["matters"] is not False for key in doc["asked"]) else [])])


# ------------------------------------------------------------------ the steps

class _Stop(Exception):
    """How a step ends: the `state` of the job, the sentence for its user, the reason in English. `reads`: the things whose digests it keeps, when they are not all those of `READS` and `WAITS_ON`; () when no digest would see what it
    waits for, so that the next run makes it again. `needed`: the bytes that it needs on the disk, when there is no room for them."""

    def __init__(self, state: str, says: str, why: str, reads: tuple | None = None, needed: int | None = None):
        super().__init__(why)
        self.state, self.says, self.why, self.reads, self.needed = state, says, why, reads, needed


class _Run:
    """One run of a job. What the steps read and no step changes (the site, the judge, the engine) is asked once in a run."""

    def __init__(self, arch: Arch, config: dict, official_only: bool, tools, note: Callable[[str], None]):
        self.arch, self.config, self.official_only, self.tools, self.note = arch, config, official_only, tools, note
        self.doc = arch.read()
        self.repo, self.model = self.doc["repo"], name_of(self.doc["repo"])
        self.maker, self.table, self.vocabulary = (os.path.join(arch.work, name) for name in ("maker", "table.json", "table-text.json"))

    def go(self, quant: str | None, context: int | None, until: str | None) -> dict:
        """Make each step that does not stand, up to `until`; the first one that is not done ends the run."""
        doc, context = self.doc, context or self.doc["context"]
        size = {"quant": quant.upper() if quant else doc["quant"] if context == doc["context"] else None, "context": context}  # for another context it is chosen again, unless he names it
        if size != {key: doc[key] for key in size}:
            doc.update(size)
            self._write()
        for name in STEPS[:STEPS.index(until or STEPS[-1]) + 1]:
            if not self._stands(name):
                self._make(name, getattr(self, "_" + name))
            if self._step(name)["state"] != "done":
                return self._stopped(name)
        return self._ends("ready", SAYS["ready"], "") if name == STEPS[-1] else doc

    def land(self) -> dict:
        """Bring the part that is right into the engine, and end the step `table` with it. A landing that is cut leaves the part due: the next one takes back what is half done (`archbrain.land`) and makes it whole."""
        if not _due(self.doc) or not self._stands("table"):
            raise ArchError("%s has no part to bring into the engine; `scripts/overgear arch run %s` says how far it is" % (self.arch.id, self.arch.id))
        self._make("table", self._landing)
        return self.doc if self._step("table")["state"] == "done" else self._stopped("table")

    def _step(self, name: str) -> dict:
        return self.doc["steps"][STEPS.index(name)]

    def _write(self) -> None:
        self.arch.write(self.doc)

    def _stopped(self, name: str) -> dict:
        step = self._step(name)
        return self._ends(step["state"], step["says"], step["why"])

    def _ends(self, state: str, says: str, why: str) -> dict:
        if (self.doc["state"], self.doc["says"], self.doc["why"]) != (state, says, why):
            self.doc.update(state=state, says=says, why=why)
            self._write()
        return self.doc

    def _stands(self, name: str) -> bool:
        """Whether a step has ended and all that it read is what it was. Weights that are gone are brought again only when a step that reads them has to be made."""
        step = self._step(name)
        try:
            if not step["inputs"] or any(self._now(read) != digest for read, digest in step["inputs"].items()):
                return False
        except _Stop:  # a program that it needs is gone: made again, the step says so
            return False
        if name == "weights":
            return all(map(os.path.isfile, _published(self.source, self.repo, self.config))) or self._stands("cut") and (self._step("cut")["state"] != "done" or self._stands("file"))
        return name != "file" or os.path.isfile(self.doc["file"])

    def _make(self, name: str, work: Callable[[], tuple[str, str]]) -> None:
        """Make one step, whose work is `work`, and write in the record how it ended."""
        step, began = self._step(name), time.monotonic()
        self.doc.update(state="running", says=doing(self.doc, name), why="", needed=None)
        step.update(state="running", says=self.doc["says"], why="", at=_now(), inputs={}, seconds=None)
        self._write()
        self.note(self.doc["says"])
        try:
            end = _Stop("done", *work())
        except _Stop as stop:
            end = stop
        except Exception as error:
            self.arch.journal(name, traceback.format_exc())
            end = self._fallen(name, error)
        reads = end.reads if end.reads is not None else READS[name] + (WAITS_ON[name] if end.state == "waits" else ())
        os.sync()  # the machine can go off here: what the step left must not be younger than the record that names it
        try:
            inputs = {read: self._now(read) for read in reads}
        except _Stop:  # it ended before it came to a program that is not installed
            inputs = {}
        self.doc["needed"] = end.needed
        step.update(state=end.state, says=end.says, why=end.why, at=_now(), inputs=inputs, seconds=round(time.monotonic() - began, 1))
        self._write()

    def _fallen(self, name: str, error: Exception) -> _Stop:
        """What an exception of a tool means: too little room (`needed`, and `lacks` of it), something that it says to the user itself (`says`), else an error."""
        if needed := getattr(error, "needed", None):
            return _Stop("waits", SAYS["room"] % (self.model, choose._gb(error.lacks)), str(error), reads=(), needed=needed)
        if says := getattr(error, "says", None):
            return _Stop("waits", says, str(error), reads=())
        return _Stop("failed", SAYS["failed"] % self.model, "%s: %s: %s" % (name, type(error).__name__, error), reads=())

    # ---- what the steps read

    def _now(self, read: str) -> str:
        """The digest that a thing of `READS` and `WAITS_ON` has now."""
        found = {
            "repository": lambda: self.revision,
            "model": lambda: [self._contents("model"), self.source["tensors"]],
            "words": lambda: self._contents("words"),
            "weights": lambda: self._contents("weights"),
            "consent": self._allowed,
            "library": lambda: [self.newest.transformers, self._class_in(self.newest)],
            "release": lambda: self.named[0] and self.named[0].transformers,
            "general": lambda: self.general,
            "engine": lambda: self.engine.stamp,
            "judge": lambda: self.seal,
            "programs": lambda: self.programs,
            "brain": self._brains_name,
            "maker": lambda: _content(os.path.join(self.maker, "MAKER.json")),
            "table": lambda: _content(self.table),
            "vocabulary": lambda: _content(self.vocabulary),
            "size": lambda: [self.doc["quant"], self.doc["context"]],
            "quant": lambda: self.doc["quant"],
            "file": lambda: [os.stat(self.doc["file"]).st_size, os.stat(self.doc["file"]).st_mtime_ns] if os.path.isfile(self.doc["file"] or "") else None,
        }[read]()
        return hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()[:16]

    @functools.cached_property
    def source(self) -> dict | None:
        return self.arch.source()

    @functools.cached_property
    def revision(self) -> str:
        """The commit of the repository today; the one that the look read when the site does not answer."""
        try:
            return hf.revision(self.repo)["sha"]
        except hf.HfError:
            if self.source is None:
                raise
            return self.source["sha"]

    @functools.cached_property
    def newest(self):
        return self._installed(self.tools.environment)

    @functools.cached_property
    def named(self) -> tuple:
        """The environment with the official release that the configuration names, which is installed when it is not there, and ""; None and the reason as long as it cannot be had, None and "" when it names none. The name is a
        stranger's: only its number is used."""
        release = re.match(r"\d+\.\d+\.\d+", str(self.source["library"]))
        if not release:
            return None, ""
        try:
            return self._release(release[0]), ""
        except (ValueError, OSError) as error:
            return None, str(error)

    @functools.cached_property
    def engine(self):
        return self._installed(self.tools.engine, note=self.note)

    @functools.cached_property
    def seal(self) -> str:
        return self.tools.seal()

    @functools.cached_property
    def programs(self) -> list:
        """The files of the judge's folder that are not all under its seal: those that look for a table, that read the words and that cut the weights. What one of them could not do, a later one may."""
        return [[os.path.basename(path), _content(path)] for ending in ("*.py", "*.json") for path in sorted(glob.glob(os.path.join(glob.escape(archfile.JUDGE), ending)))]

    @functools.cached_property
    def general(self) -> list:
        """The patches and the options of the family of the written engines."""
        return [[os.path.basename(path), _content(path)] for ending in ("*.patch", "*.json") for path in sorted(glob.glob(os.path.join(glob.escape(trees.SCRIPTS), "llama-fm-patches", ending)))]

    def _installed(self, call: Callable, *args, **more):
        """What a tool gives that needs a program of this machine: a job without it waits for it."""
        try:
            return call(*args, **more)
        except (ValueError, OSError) as error:
            raise _Stop("waits", SAYS["programs"], str(error), reads=()) from None

    def _release(self, number: str):
        """The environment with an official release of the library, which is installed beside the newest one when it is not there."""
        try:
            return self.tools.environment(number)
        except ValueError:
            self.tools.install(number)
            return self.tools.environment(number)

    def _env(self):
        """The environment that the reference ran in. An environment that was made again has the newest release alone; one that is not there at all is not made from here."""
        return self.newest if self.doc["library"] == self.newest.transformers else self._installed(self._release, self.doc["library"])

    def _contents(self, kind: str) -> list:
        """The files of one kind (`_kind`), each with its digest: of what the look copied, or as the site says."""
        return [[file["path"], _content(os.path.join(self.arch.work, file["path"])) or file["sha256"]] for file in self.source["files"] if _kind(file["path"]) == kind]

    def _allowed(self) -> str:
        """What may be the reference: the maker's `program`, the official `class` alone, or `ask` as long as he has not said."""
        if self.official_only or not self.source["own_program"]:
            return "class"
        return "program" if consent() else "ask"

    def _brains_name(self) -> str | None:
        try:
            return drivers.brain(self.config)
        except drivers.DriverError:
            return None

    # ---- the steps: each returns its sentence and what a programmer should know of it, or raises what stops it

    def _look(self) -> tuple[str, str]:
        self.source = self.tools.read_source(self.repo, self.arch.work, revision=self.revision, note=self.note)
        archfile.configuration(self.arch.work, self.repo)  # before anything reads it: one that is none is said in plain words
        look = self.tools.look(self.source, self.arch.work)
        self.doc["way"] = look["way"]
        public = [SAYS["public"]] if self.tools.public(self.source["model_type"], self.model) else []
        if look["way"] == "wait":
            raise _Stop("waits", " ".join([look["says"] or SAYS["memory"] % self.model, *public]), look["why"])
        return " ".join([SAYS["known" if look["way"] == "table" else "unknown"], *public]), look["why"]

    def _maker(self) -> tuple[str, str]:
        """The reference: the maker's program before the official class, and each with the newest release of the library before the one that the configuration names."""
        allowed, why = self._allowed(), []
        self.doc.update(reference=None, library=None)
        if allowed == "ask":
            raise _Stop("asks", SAYS["question"] % self.model, "the repository brings its own program, and the user has not said that it may run: an upgrade asks for it, and --official-only goes on without it")
        for reference in ("program", "class") if allowed == "program" else ("class",):
            for which in ("newest", "named"):
                env, missing = (self.newest, "") if which == "newest" else self.named
                if missing and missing not in why:
                    why.append(missing)
                if env is None or which == "named" and env.transformers == self.newest.transformers or reference == "class" and self._class_in(env) is None:
                    continue
                shutil.rmtree(self.maker, ignore_errors=True)
                try:
                    made = self.tools.prepare(env, self.arch.work, self.maker, own_code=reference == "program")
                except ValueError as error:
                    why.append("%s with transformers %s: %s" % (reference, env.transformers, error))
                    continue
                self.doc.update(reference=reference, library=env.transformers)
                return SAYS[reference], "; ".join([*why, *(["the official class gives other numbers than the maker's program"] if made["agree"] is False else [])])
        raise _Stop("waits", SAYS["no reference"] % self.model, "; ".join(why) or "no official class reads %s" % self.source["model_type"])

    def _table(self) -> tuple[str, str]:
        if _due(self.doc) and self.doc["part"]["maker"] == self._now("maker"):
            raise self._to_land()
        env = self._env()
        self.doc.update(asked=[], part=self._part_of_its_kind(env))
        if not self.doc["part"]:
            try:
                found = self.tools.search(env, self.engine, self.maker, self.arch.work)
            except ValueError as error:  # an option that no rule of the program fills: there is no table
                raise _Stop("waits", SAYS["no numbers"] % self.model, str(error)) from None
            self.doc["tried"] = found["tried"]
            if not found["passed"]:
                self._ask_the_brain(env, found)
        self.doc["asked"] = self._answer_the_keys(env)
        self._judged(self._verdict(env))
        misfits = self.tools.misfits(self._on_the_real_names(self.table), as_its_class_reads_it(self.arch.work, self.maker), self.source["tensors"])
        if misfits:
            raise _Stop("waits", SAYS["real sizes"] % self.model, "; ".join(misfits))
        return SAYS["right"], ""

    def _on_the_real_names(self, table: str) -> dict:
        return self.tools.on_the_real_names(_read(table), archfile.configuration(self.arch.work, self.repo), self.source["tensors"])

    def _class_in(self, env) -> str | None:
        return official_class(env, archfile.configuration(self.arch.work, self.repo))

    def _verdict(self, env) -> dict:
        return self.tools.verdict(env, self.engine, self.maker, self.table, os.path.join(self.arch.work, "verdict"))

    def _judged(self, verdict: dict) -> None:
        """Stop unless the judge says that the numbers are right: its word alone ends `table` and `cut`."""
        if not verdict["passed"]:
            raise _Stop("waits", SAYS["no numbers"] % self.model if verdict["passed"] is None else self._apart(verdict), verdict["message"])

    def _apart(self, place: dict) -> str:
        """Where the numbers part, for the user, who counts the layers from 1."""
        return SAYS["wrong numbers"] % self.model if place.get("layer") is None else SAYS["wrong layer"] % (self.model, place["layer"] + 1)

    @functools.cached_property
    def brain(self):
        return self.tools.Brain(self.config, self.arch.work, note=self.note)

    def _ask_the_brain(self, env, found: dict) -> None:
        """What the program did not find: values of the table, which is right in `table.json` when this returns, or, when the table has no word for one part, the body of that part, which stops the job until it is in the engine.
        The job stops too where the numbers part. When the brain does not answer it is asked again in the next run; when there is none, or no part can be written, nothing changes until something that the step read does."""
        work, reads = self.arch.work, None
        try:
            if self.doc["way"] == "table":
                found = self.tools.values(self.brain, env, self.engine, self.maker, found, work)
            else:
                found = self.tools.block(self.brain, env, self.engine, self.maker, _read(os.path.join(work, "LOOK.json")), _read(self.table), work)
            why = "the brain did not find it either"
        except Exception as error:
            self.arch.journal("brain", traceback.format_exc())
            why, reads = "the brain was not asked: %s" % error, None if isinstance(error, drivers.DriverError) or getattr(error, "part_is_wrong", False) else ()
        if not found["passed"]:
            place = found.get("end") or found.get("best") or {}
            raise _Stop("waits", self._apart(place), "the numbers part at %s; %s" % (json.dumps(place), why), reads=reads)
        if self.doc["way"] == "part":
            self.doc["part"] = {"name": found["name"], "maker": self._now("maker"), "landed": False}
            raise self._to_land()

    def _parts_name(self) -> str:
        """The `<name>` of `fm-<name>`, the part of its own of this kind of model."""
        return importlib.import_module("overgear.archbrain").part_name(archfile.configuration(self.arch.work, self.repo))

    def _to_land(self) -> _Stop:
        return _Stop("waits", SAYS["lands"], "the part fm-%s gives the right numbers and is not in the engine yet: `scripts/overgear arch land %s`" % (self.doc["part"]["name"], self.arch.id), reads=("maker",))

    def _part_of_its_kind(self, env) -> dict | None:
        """The part of this kind of model that a job has brought into the engine, this job before the others, when the judge finds it right for this model too: its table is then in `table.json`, and nobody is asked for another."""
        name = self._parts_name()
        for arch in sorted(every(), key=lambda arch: arch.id != self.arch.id) if self.doc["way"] == "part" else []:
            part, table, found = arch.read()["part"], os.path.join(arch.work, "fm-%s.json" % name), os.path.join(arch.work, "TABLE.json")
            if part and part["landed"] and os.path.isfile(table) and os.path.isfile(found):  # the job that wrote the part has its table
                shutil.copyfile(table, self.table)
                if arch.id != self.arch.id:
                    shutil.copyfile(found, os.path.join(self.arch.work, "TABLE.json"))  # what the class adds, which is the same one
                if self._verdict(env)["passed"]:
                    return {"name": name, "maker": self._now("maker"), "landed": True}
        return None

    def _landing(self) -> tuple[str, str]:
        """The step `table` from the landing of its part on. Nothing has asked for the engine before: it is another one from then on."""
        try:
            self.tools.land(self.doc["part"]["name"], self.arch.work, note=self.note)
        except ValueError as error:
            if not getattr(error, "part_is_wrong", False):  # a build that failed, a file that he is changing: the part waits for its landing as before
                raise _Stop("waits", SAYS["failed"] % self.model, str(error), reads=("maker",)) from None
            self.doc["part"] = None
            raise _Stop("waits", SAYS["piece"] % self.model, str(error)) from None
        self.doc["part"]["landed"] = True
        self._write()
        return self._table()

    def _answer_the_keys(self, env) -> list[dict]:
        """The keys of the configuration that nobody reads and no rule settles, with the brain's answers: `matters` False closes one, True or None leaves a doubt, which does not stop the job. When the user has said no to the
        maker's program nobody is asked: that program alone would know."""
        keys, asked = self.tools.keys(env, self.engine, self.maker, self.arch.work), []
        for key in keys:
            if key["by"] != "doubt":
                continue
            answer = {"matters": None, "why": key["why"]}
            if not (self.official_only and self.source["own_program"]):
                try:
                    answer = self.tools.key(self.brain, key, self.arch.work)
                except Exception:
                    self.arch.journal("brain", traceback.format_exc())
            asked.append({"key": key["key"], "value": key["value"], "matters": answer["matters"], "why": answer["why"]})
        fsio.write_json(os.path.join(self.arch.work, "KEYS.json"), keys)
        return asked

    def _text(self) -> tuple[str, str]:
        read = self.tools.text(self._env(), self.engine, self.maker, self.arch.work, self.table, self.arch.work)
        why = ", ".join("%s %s" % (key, json.dumps(value, ensure_ascii=False)) for key, value in read.items() if key != "passed" and value is not None)
        if not read["passed"]:
            raise _Stop("waits", SAYS["words"] % self.model, why)
        fsio.write_json(self.vocabulary, self._on_the_real_names(self.vocabulary))  # every step from here on converts the maker's files
        return SAYS["read"], why

    def _weights(self) -> tuple[str, str]:
        if not self.tools.measured():  # the last step would let no file pass
            raise _Stop("waits", SAYS["not measured"] % self.model, "judge/texts/EXPECTED.json has no numbers: they are to be measured on this card with two engines that are right", reads=())
        folder, paths, quant, config = self._folder(), _published(self.source, self.repo, self.config), self.doc["quant"], archfile.configuration(self.arch.work, self.repo)
        try:
            self.doc["quant"] = self.tools.quant_for(firemine_cli.local_app(self.config), self.source, self.doc["context"], quant, maker_config=config)
        except archfile.ArchFileError as error:  # another machine would do, or another word of his: no digest sees either
            self.doc.update(quant=None, context=None)  # so that he can ask without
            raise _Stop("waits", SAYS["no such file"] % (self.model, quant) if quant else SAYS["too large"] % self.model, str(error), reads=()) from None
        self.tools.need(self.source, self.doc["quant"])  # too little room for all that stands on the disk at once is said before the first byte
        with self._brings(paths) as entry:
            for file, path in zip(self.source["files"], paths):  # the look has copied the words and the program of today, and a download does not replace those that another day brought
                copy = os.path.join(self.arch.work, file["path"])
                if os.path.isfile(copy) and path in [brought["path"] for brought in entry["files"]]:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    shutil.copyfile(copy, path)
            entry["quant"] = self.tools.weights(self.source, folder, note=self.note)["quant"]
        return SAYS["weights"] % choose._gb(sum(map(os.path.getsize, paths))), ""

    def _cut(self) -> tuple[str, str]:
        self._judged(self.tools.cut(self._env(), self.engine, self.maker, self.source, self._folder(), self.vocabulary, self.arch.work, self.config))
        return SAYS["layers"], ""

    def _file(self) -> tuple[str, str]:
        if os.path.lexists(self._path) and self._path not in [file["path"] for entry in self.doc["brought"] for file in entry["files"]]:
            raise ArchError("%s is there already and this job did not make it; move it away" % self._path)
        self.doc["file"] = None
        self._drop(self._whole)  # one of another table
        self._smaller()
        self.doc["file"] = self._path
        return SAYS["file"] % (self.doc["quant"], choose._gb(os.path.getsize(self._path))), ""

    def _card(self) -> tuple[str, str]:
        judged = self.tools.card(self.doc["file"], self.arch.work, self.config, again=lambda: self._smaller(guards=True), note=self.note)
        self._drop(self._whole)
        why = "surprise %s, limit %s, guards %s" % tuple(json.dumps(judged[key]) for key in ("surprise", "limit", "guards"))
        if not judged["passed"]:
            raise _Stop("waits", SAYS["surprised"] % self.model, why)
        return SAYS["card"], why

    # ---- the files

    def _folder(self) -> str:
        """Where the files of the model are, as those of every download: a folder of its name in the folder of the models."""
        folder = find._directory(self.config, self.repo)
        os.makedirs(folder, exist_ok=True)
        return folder

    @property
    def _path(self) -> str:
        return _file(self.doc, self.config)

    @property
    def _whole(self) -> str:
        """The weights of the maker in one file, from which the smaller one is made."""
        return self._path + ".whole"

    def _smaller(self, guards: bool = False) -> None:
        """Make the file of the job, with the guards for the rounding of the card when `guards` says so; the weights in one file are made first when they are not there."""
        env, table = self._env(), _read(self.vocabulary)
        keys = {"general.basename": self.model, "general.source.url": "%s/%s" % (hf.BASE_URL, self.repo), "overgear.arch": self.arch.id}
        if guards:
            keys.update({"%s.compose.%s" % (table["architecture"], key): True for key in ("f16_guard_matrices", *(["f16_guard_experts"] if table["options"].get("expert_layers") else []))})
        if not os.path.isfile(self._whole):
            self._drop(self._whole + ".part")  # of a run that was cut: its room is free
            kind = self.tools.need(self.source, self.doc["quant"])["whole_type"]
            self._put(self._whole, kind.upper(), lambda out: self.tools.whole(env, self.engine, self._folder(), self.vocabulary, out, kind))
        self._put(self._path, self.doc["quant"], lambda out: self.tools.smaller(self.engine, self._whole, self.doc["quant"], out, keys))

    def _put(self, path: str, quant: str, make: Callable[[str], object]) -> None:
        """Have `make` write a file beside its place, and put it there once it is whole."""
        with self._brings([path]) as entry:
            entry["quant"] = quant
            make(path + ".part")
            os.replace(path + ".part", path)

    @contextlib.contextmanager
    def _brings(self, paths: list[str]) -> Iterator[dict]:
        """For as long as the files `paths` are brought or made, their entry of `brought`: those that were not here stand in it before their first byte, and with their size and their time afterwards, also when a stop cuts it. With
        no time it is the `.part` that an upgrade offers to delete. A file that was here before is his."""
        entry = next((entry for entry in self.doc["brought"] if any(file["path"] in paths for file in entry["files"])), None)
        if entry is None:
            entry = {"repo": self.repo, "quant": None, "files": [], "bytes": 0}
            self.doc["brought"].append(entry)
        known = [file["path"] for file in entry["files"]]
        entry["files"] += [{"path": path, "bytes": None, "mtime_ns": None} for path in paths if path not in known and not os.path.lexists(path)]
        self._write()
        try:
            yield entry
        finally:
            for file in entry["files"]:
                facts = os.stat(file["path"]) if os.path.isfile(file["path"]) else None
                file.update(bytes=facts and facts.st_size, mtime_ns=facts and facts.st_mtime_ns)
            entry["bytes"] = sum(file["bytes"] or 0 for file in entry["files"])
            self.doc["brought"] = [entry for entry in self.doc["brought"] if entry["files"]]
            self._write()

    def _drop(self, path: str) -> None:
        """Take away what a step made for the next one alone."""
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.unlink(path)
        self.doc["brought"] = [entry for entry in self.doc["brought"] if [file["path"] for file in entry["files"]] != [path]]


def run(arch: Arch, config: dict, quant: str | None = None, context: int | None = None, until: str | None = None, official_only: bool = False, tools=TOOLS, note: Callable[[str], None] = print) -> dict:
    """Take the job as far as it goes, or as far as the step `until`, and return its record. `quant` and `context` are the user's; those of the last run stay when they are None. `official_only`: he said no to the maker's program.
    ArchError when another process makes it."""
    with arch.only_one():
        return _Run(arch, config, official_only, tools, note).go(quant, context, until)


def land(arch: Arch, config: dict, tools=TOOLS, note: Callable[[str], None] = print) -> dict:
    """Bring the part of its own that the job has, once the judge has found it right, into the engine of the written models, and return the job's record with the step `table` ended. ArchError when there is no such part, and when another
    process makes the job."""
    with arch.only_one():
        return _Run(arch, config, arch.read()["reference"] == "class", tools, note).land()  # what the brain is asked of the keys is what the run before would ask


# ------------------------------------------------------------------ the command

def _cmd_new(args) -> int:
    campaign.refuse_under_executor("arch new")
    arch = make(args.repo)
    print("%s: %s" % (arch.id, arch.read()["repo"]))
    print("next: scripts/overgear arch run %s" % arch.id)
    return 0


def _cmd_run(args) -> int:
    campaign.refuse_under_executor("arch run")
    arch = Arch.open(args.id)
    with jobs.sigterm_unwinds():
        return _told(arch, run(arch, firemine_config.load(), args.quant, args.context, args.until, args.official_only, tools=TOOLS, note=functools.partial(print, flush=True)), args.until)


def _cmd_land(args) -> int:
    campaign.refuse_under_executor("arch land")
    arch = Arch.open(args.id)
    with jobs.sigterm_unwinds():
        return _told(arch, land(arch, firemine_config.load(), tools=TOOLS, note=functools.partial(print, flush=True)), "table")


def _told(arch: Arch, doc: dict, until: str | None) -> int:
    """Print how a run ended that was to come as far as the step `until`, and return its exit code."""
    made = next((number for number, step in enumerate(doc["steps"]) if step["state"] != "done"), len(STEPS))
    if until and STEPS.index(until) < made:  # what waits is after it
        return 0
    if doc["state"] == "failed":
        raise ArchError("%s; %s has the rest" % (doc["why"], arch.diary))
    print(doc["says"] + ("\nwhy: " + doc["why"] if doc["why"] else ""))
    if _due(doc):
        print("next: scripts/overgear arch land %s" % arch.id)
    return CODES[doc["state"]]


def _cmd_show(args) -> int:
    if args.id is None:
        for doc in [arch.read() for arch in every()]:
            print("%s %s %s: %s" % (doc["id"], doc["state"], doc["repo"], doc["says"]))
        return 0
    arch = Arch.open(args.id)
    doc = arch.read()
    print("%s %s %s: %s" % (doc["id"], doc["state"], doc["repo"], doc["says"]))
    for name in ("why", "way", "reference", "library", "quant", "context", "file", "needed"):
        if doc[name]:
            print("%s: %s" % (name, doc[name]))
    if doc["part"]:
        print("part: %s, %s" % (doc["part"]["name"], "right and not in the engine yet" if _due(doc) else "in the engine"))
    for step in doc["steps"]:
        if step["state"] != "open":
            print("- %s, %s%s: %s%s" % (step["name"], step["state"], "" if step["seconds"] is None else ", %.1f s" % step["seconds"], step["says"], " (%s)" % step["why"] if step["why"] else ""))
    for key in doc["asked"]:
        print("- key %s = %s, %s: %s" % (key["key"], json.dumps(key["value"], ensure_ascii=False), {False: "settled by the brain", True: "in doubt, and the brain says that it matters", None: "in doubt"}[key["matters"]], key["why"]))
    print("folder: %s" % arch.dir)
    return 0


def _cmd_exam(args) -> int:
    campaign.refuse_under_executor("arch exam")
    from overgear import archexam  # it asks this module for its tools

    with jobs.sigterm_unwinds():
        return archexam.command(args)


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "arch", "write the support of an engine for a model that none reads: new, run, land, show, exam", cli.guarded(lambda args: args.act(args), ERRORS))
    actions = group.add_subparsers(dest="arch_command", metavar="ACTION", required=True)

    new_ = actions.add_parser("new", help="make the job of a repository, or name the one that there is", description="make the job of a repository, or name the one that there is")
    new_.add_argument("repo", metavar="owner/name", help="the id of the repository with the maker's weights")
    new_.set_defaults(act=_cmd_new)

    run_ = actions.add_parser("run", help="make the steps of a job that do not stand", description="make the steps of a job that do not stand", epilog=EXIT_CODES, formatter_class=argparse.RawDescriptionHelpFormatter)
    run_.add_argument("id", help="the job's id: a1, a2, ...")
    run_.add_argument("--quant", metavar="Q", help="the user's quantization (default: that of the last run, else the largest that fits)")
    run_.add_argument("--context", type=find._positive, metavar="N", help="the context in tokens that the file must fit at (default: that of the last run)")
    run_.add_argument("--until", choices=STEPS, metavar="STEP", help="stop once this step is made: %s" % ", ".join(STEPS))
    run_.add_argument("--official-only", action="store_true", help="the user said no to the maker's program: only an official class may be the reference")
    run_.set_defaults(act=_cmd_run)

    land_ = actions.add_parser("land", help="bring the missing part of a job into the engine, once it is right", epilog=EXIT_CODES, formatter_class=argparse.RawDescriptionHelpFormatter,
                               description="bring the missing part of a job into the engine, once it is right, and end the step `table` with it; the job goes on with `arch run`")
    land_.add_argument("id", help="the job's id: a1, a2, ...")
    land_.set_defaults(act=_cmd_land)

    show = actions.add_parser("show", help="how a job is, and each of its steps (without an id: a line for each job)", description="how a job is, and each of its steps (without an id: a line for each job)")
    show.add_argument("id", nargs="?", help="the job's id: a1, a2, ...")
    show.set_defaults(act=_cmd_show)

    exam = actions.add_parser("exam", help="what writes engines, on models whose answer is known (without a name: all of them)", epilog="Exit codes: 0 every exam passed; 1 one did not, or an error.",
                              description="what writes engines, on published models whose answer is known: no weights, no network, nothing installed (without a name: all of them)")
    exam.add_argument("names", nargs="*", metavar="NAME", help="an exam, a folder of overgear/archexams/")
    exam.add_argument("--no-brain", action="store_true", help="leave out the exams in which the brain writes a part")
    exam.set_defaults(act=_cmd_exam)
