"""What waits for a night of `overgear night`, read from the files of the campaigns, of the lab and of the clues, and the dossiers of the nights that were.

Nobody fills a queue: `waiting` makes the list anew each time that it is asked, so a night that was killed repeats nothing, and what the day did in the meantime is seen. It writes nothing and starts nothing. Its items,
in the order in which a night does them, are `{"kind", "what", "key", "says"}`: `says` is the Italian of the thing (`WORDS`), `key` what a night does once and what fails, and some have more, for the hand that does them:

- `adopt`: an adopted campaign whose loop kept a faster start (`Campaign._improve_step`): what its numbers still need, then the adoption in the place of the first (`adopt --again`);
- `check`: an adopted start that nobody has tried with a real tool (`Campaign.next_step` asks for `brain check`);
- `carry`: the change of a code job of overgear's own (of a loop, or of a scout that a loop asked for) that measured faster, on its way into the engine of the launcher (`bump new --carry`): first one that has begun;
- `batch`: a batch that was begun or never run, of a night, of a loop's plan or of the fix of a clue; that of a bump, of an exam or of a person is left alone (`lift`: a pause of the night's own is on it);
- `loop`: an adopted campaign whose loop has something to look for;
- `jobs`: the code jobs of the loops that no batch has, each with its speed; one that no batch would take is an item of its own, with the sentence (`refused`);
- `again`: a code job of a loop that failed, for a model that has not worked on it (`brain`);
- `repair`: an open clue, one step further (`stage`): `fix`, `carry`, `again`, `review`, `redo`, `land`;
- `official`: a model on an engine that overgear wrote, once the newest release of llama.cpp knows it (`upgradearch.official`, which fetches the releases once a day). It is the last because the upgrade that it begins ends the night.

A campaign whose model cannot be started, or is larger than the card and the RAM together, is passed over in every row: one series on such a model takes longer than a night.

What a person said to leave alone (`leave`, kept in `LEFT.json` beside the nights) is in no row until it is taken back (`take`).

What only a person can go on with is `for_a_person`, in Italian: it is the last part of the page.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
from collections.abc import Iterator
from datetime import datetime, timedelta

from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import archs, batch, brain, bump, bumpfile, cluefix, clues, code, drivers, find, fsio, improve, launcher, paths, scout, strangers, trees, upgradearch
from overgear.campaign import ADOPTED_FILE, Campaign

NIGHTS_DIR = "nights"
NIGHT_FILE, PAGE_FILE, JOURNAL_FILE, RUN_LOCK = "NIGHT.json", "NIGHT.md", "DIARIO.md", "RUN.lock"
LEFT_FILE = "LEFT.json"  # beside the nights: what a person said to leave alone
# What the page calls each kind of work; `%s` is the name of the model.
WORDS = {"adopt": "Il passaggio di %s alle impostazioni più veloci", "check": "Il controllo di %s come motore di overgear", "carry": "Il passaggio di %s al motore più veloce", "batch": "Il lavoro sul codice del motore di %s",
         "jobs": "Il lavoro sul codice del motore di %s", "loop": "Il tentativo di rendere più veloce %s", "again": "Il secondo tentativo sul motore di %s", "repair": "Il tentativo di riparare un mio errore",
         "official": "Il passaggio di %s al motore ufficiale"}
# The four reasons that the page gives for what did not work: of the state of a job, a batch or a record, never the words of a program.
NOT_PASSED, NOT_FASTER, NOT_BUILT, BROKEN = "non passa i controlli", "non è più veloce", "non si riesce a costruire", "si è interrotto per un errore"
SLOWER_KERNEL = "no shape where the new kernel takes"  # how the check of a kernel's time says that it is not faster (`overgear.kernel`)
LEFT_OUT_DAYS = 14  # how long what failed in two nights is left alone
CARRIES = 2  # how many changes of one clue may fail to be carried to today's code before a person looks at it
READ, LAND = "review", "land"  # the stages of a repair that take minutes

_ID = re.compile(r"n[1-9][0-9]*")
_CODE = re.compile(r"c[1-9][0-9]*")

# What a file of the lab that somebody deleted or that is half written can raise here: what it is of is passed over.
UNREADABLE = tuple(dict.fromkeys((OSError, KeyError, TypeError, *batch.ERRORS, *improve.ERRORS, *clues.ERRORS, *bumpfile.ERRORS)))


class NightError(ValueError):
    """A night that is not made, or a step that is not taken back; `italian` is what the user reads of it."""

    def __init__(self, message: str, italian: str | None = None):
        super().__init__(message)
        self.italian = italian


# ------------------------------------------------------------------ the dossiers

def nights_root() -> str:
    return os.path.join(paths.lab_root(), NIGHTS_DIR)


class Night:
    """The dossier of a night, `<lab>/nights/n<N>/`, with what `jobs.submit` and `jobs.announce` ask of a campaign: `dir` (its jobs are in `jobs/`), `state["slug"]` (its id), `add_job` and `journal`."""

    def __init__(self, directory: str):
        self.dir = directory
        self.state = {"slug": os.path.basename(directory), "invariants": {}}

    @classmethod
    def open(cls, night_id: str) -> Night:
        found = cls(os.path.join(nights_root(), night_id))
        if not _ID.fullmatch(night_id) or not os.path.isfile(os.path.join(found.dir, NIGHT_FILE)):
            raise NightError("no night %r in %s (the ids look like n1, n2, ...)" % (night_id, nights_root()), "Non c'è niente da togliere.")
        return found

    def read(self) -> dict:
        path = os.path.join(self.dir, NIGHT_FILE)
        try:
            with open(path, encoding="utf-8") as stream:
                return json.load(stream)
        except (OSError, ValueError) as error:
            raise NightError("cannot read %s: %s" % (path, error)) from None

    def write(self, doc: dict) -> None:
        fsio.write_json(os.path.join(self.dir, NIGHT_FILE), doc)

    def add_job(self, job_id: str) -> None:
        """A campaign lists its jobs in `stato.json`; a night's are the files of `jobs/`, so there is nothing to list."""

    def journal(self, kind: str, text: str) -> None:
        """Append `## <ISO time> <kind>` and `text` to `DIARIO.md`: the program's own words, which the page does not have."""
        self._append("## %s %s\n%s\n" % (_now(), kind, text.rstrip("\n")))

    def printed(self, line: str) -> None:
        """Append a line that a command printed, under its entry."""
        self._append("    %s\n" % line)

    def _append(self, text: str) -> None:
        with open(os.path.join(self.dir, JOURNAL_FILE), "a", encoding="utf-8") as stream:
            stream.write(text)

    @contextlib.contextmanager
    def only_one(self) -> Iterator[None]:
        """Hold `RUN.lock` for the body of the `with`; NightError when another process has it. The system lets it go however the process ends."""
        with open(os.path.join(self.dir, RUN_LOCK), "a", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise NightError("night %s is run by another process: wait for its job" % self.state["slug"]) from None
            yield


def now() -> datetime:
    """The local time, with its zone: that by which a batch reads its hours (`batch._wall`)."""
    return batch._wall().astimezone()


def _now() -> str:
    return now().isoformat(timespec="seconds")


def make(minutes: int) -> Night:
    """The next `<lab>/nights/n<N>/`, with nothing done."""
    root = nights_root()
    os.makedirs(root, exist_ok=True)
    lock = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)  # two calls never get the same number
        night = Night(os.path.join(root, "n%d" % (max((int(name[1:]) for name in os.listdir(root) if _ID.fullmatch(name)), default=0) + 1)))
        os.mkdir(night.dir)
    finally:
        os.close(lock)
    night.write({"id": night.state["slug"], "state": "running", "why": None, "minutes": minutes, "spent_s": 0.0, "started": _now(), "ended": None, "steps": [], "child": None, "people": [], "says": None})
    return night


def every() -> list[tuple[Night, dict]]:
    """The nights and their records, the first one first. One that cannot be read is left out."""
    root, found = nights_root(), []
    for name in sorted((name for name in (os.listdir(root) if os.path.isdir(root) else []) if _ID.fullmatch(name)), key=lambda name: int(name[1:])):
        night = Night(os.path.join(root, name))
        with contextlib.suppress(NightError):
            found.append((night, night.read()))
    return found


def left_out(nights: list[tuple[Night, dict]]) -> dict[str, dict]:
    """The keys that a night does not try now, each with the last of its steps and the day of the next try (`until`): what failed in two nights since it last did not is left alone for `LEFT_OUT_DAYS`."""
    failed: dict = {}
    for _, doc in nights:
        for step in doc["steps"]:
            if step["state"] == "failed":
                failed.setdefault(step["key"], {})[doc["id"]] = step
            elif step["state"] == "done":
                failed.pop(step["key"], None)
    found = {}
    for key, steps in failed.items():
        last = list(steps.values())[-1]
        until = datetime.fromisoformat(last["ended"]) + timedelta(days=LEFT_OUT_DAYS)
        if len(steps) >= 2 and now() < until:
            found[key] = {**last, "until": until}
    return found


# ------------------------------------------------------------------ what a person said to leave alone

def left_alone() -> dict[str, dict]:
    """What no night goes on with because a person said so: `{<batch, code job, campaign or clue>: {"why", "at"}}`. A file that cannot be read is an error: a night must not do what somebody took out of it."""
    path = os.path.join(nights_root(), LEFT_FILE)
    try:
        with open(path, encoding="utf-8") as stream:
            found = json.load(stream)
        if not isinstance(found, dict) or not all(isinstance(entry, dict) for entry in found.values()):
            raise ValueError("no object of objects")
        return found
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise NightError("%s, which says what is left alone, cannot be read: %s" % (path, error)) from None


def _is_there(what: str) -> bool:
    """Whether `what` names a batch, a code job, a campaign or an open clue."""
    if batch._BATCH_ID.fullmatch(what):
        return os.path.isdir(os.path.join(batch.batch_root(), what))
    if _CODE.fullmatch(what):
        return os.path.isdir(code.job_dir(what))
    return os.path.isfile(os.path.join(paths.campaign_root(), what, "stato.json")) or any(entry["id"] == what for entry in open_clues())


def leave(what: str, why: str) -> None:
    """Take `what` (a batch, a code job, a clue, or a campaign with all that is made for it) out of the nights until `take`. NightError for a name that is nothing, and without a reason."""
    if not why.strip():
        raise NightError("say why %s is left alone: the next one who reads the list has nothing else" % what)
    if os.path.basename(what) != what or not _is_there(what):
        raise NightError("%s is no batch, code job, campaign or open clue; scripts/overgear night --list names what waits" % what)
    found = {**left_alone(), what: {"why": why.strip(), "at": _now()}}
    os.makedirs(nights_root(), exist_ok=True)
    fsio.write_json(os.path.join(nights_root(), LEFT_FILE), found)


def take(what: str) -> None:
    """Give `what` back to the nights."""
    found = left_alone()
    if what not in found:
        raise NightError("%s is not left alone; what is: %s" % (what, ", ".join(found) or "nothing"))
    del found[what]
    fsio.write_json(os.path.join(nights_root(), LEFT_FILE), found)


# ------------------------------------------------------------------ the campaigns

def _digest(path: str) -> str:
    """What tells one content of the file from another, in twelve digits; `none` for a file that is not there."""
    try:
        with open(path, "rb") as stream:
            return hashlib.sha256(stream.read()).hexdigest()[:12]
    except OSError:
        return "none"


class Lab:
    """What one call of `waiting` reads once: the campaigns that have a model which can be measured in a night, the code jobs and the batches."""

    def __init__(self, config: dict):
        self.config, self.registry = config, Registry(config["data_dir"])
        self.sizes: tuple | None = None
        self.left = left_alone()
        self.campaigns = self._campaigns()
        self.batches = self._batches()
        self.jobs = self._jobs()

    def name(self, model_id: str) -> str:
        return (self.registry.get(model_id) or {}).get("name") or model_id

    def measurable(self, model_id: str) -> bool:
        """Whether the launcher can start the model and it is not read from the disk while it answers."""
        if not drivers.startable(self.config, model_id):
            return False
        if self.sizes is None:
            self.sizes = find.machine_bytes(self.config)
        return find.fit(self.registry.get(model_id)["descriptor"]["bytes"]["files"], *self.sizes) in ("card", "card+ram")

    def _campaigns(self) -> dict[str, tuple[Campaign, str]]:
        """Each adopted campaign that can be measured, with the model that it adopted: that of the chat first, then the brain, then the newest adoption."""
        root, found = paths.campaign_root(), []
        engine = launcher._engine_status(launcher.launcher_url(self.config), self.config.get("api_key")) or {}
        order = [engine.get("model_id"), firemine_config.brain(self.config)]
        for slug in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            if slug in self.left:
                continue
            with contextlib.suppress(*UNREADABLE):
                made = Campaign.open(root, slug)
                adopted = made._read_json(*ADOPTED_FILE.split("/"))
                model = (adopted or {}).get("arm", {}).get("model_id")
                if model and self.measurable(model):
                    rank = order.index(model) if model in order else len(order)
                    found.append(((rank, -os.path.getmtime(os.path.join(made.dir, ADOPTED_FILE)), slug), made, model))
        return {place[2]: (made, model) for place, made, model in sorted(found, key=lambda each: each[0])}

    def _batches(self) -> dict[str, dict]:
        root, found = batch.batch_root(), {}
        for name in sorted((name for name in (os.listdir(root) if os.path.isdir(root) else []) if batch._BATCH_ID.fullmatch(name)), key=lambda name: int(name[1:])):
            with contextlib.suppress(batch.BatchError):  # one that is being made has no record yet
                found[name] = batch.Batch.open(name).read()
        return found

    def _jobs(self) -> dict[str, dict]:
        root, found = code.code_root(), {}
        for name in sorted((name for name in (os.listdir(root) if os.path.isdir(root) else []) if _CODE.fullmatch(name)), key=lambda name: int(name[1:])):
            with contextlib.suppress(code.CodeError):
                found[name] = code.load(name)
        return found

    def speeds(self) -> dict[str, dict]:
        """The speed entry of each code job that the loop of a campaign made (`improve.speed_of`), of the campaigns that can be measured."""
        found = {}
        for name in self.jobs:
            if name in self.left:
                continue
            with contextlib.suppress(*UNREADABLE):
                entry = improve.speed_of(name)
                if entry and entry["campaign"] in self.campaigns and self.measurable(entry["spec"]["model_id"]):
                    found[name] = entry
        return found


def _item(kind: str, what: str, key: str, model: str | None = None, **more) -> dict:
    return {"kind": kind, "what": what, "key": "%s:%s" % (kind, key), "says": WORDS[kind] % model if model else WORDS["repair"], **more}


# ------------------------------------------------------------------ the rows

def adoption(made: Campaign) -> list | None:
    """The next command of what a campaign has to do before the start that its loop kept takes the place of the adopted one, as its words, that of the adoption itself with them; None when there is none, or when something
    else comes first (the loop, a job that runs)."""
    step = made._improve_step()
    words = shlex.split((step or "").rpartition(" && ")[2]) if (step or "").startswith("scripts/") else []
    return words if words and words[:2] not in (["scripts/overgear", "improve"], ["scripts/overgear", "wait"]) else None


def _adoptions(lab: Lab) -> Iterator[dict]:
    for slug, (made, model) in lab.campaigns.items():
        with contextlib.suppress(*UNREADABLE):
            words = adoption(made)
            if words:
                arm = words[words.index("--arm") + 1] if "--arm" in words else os.path.join(made.dir, improve.IMPROVE_DIR, improve.ARM_FILE)
                yield _item("adopt", slug, "%s:%s" % (slug, _digest(arm)), lab.name(model))


def _checks(lab: Lab) -> Iterator[dict]:
    for slug, (made, model) in lab.campaigns.items():
        with contextlib.suppress(*UNREADABLE):
            if made.next_step() == "scripts/overgear brain check " + model:
                yield _item("check", model, "%s:%s" % (slug, _digest(os.path.join(made.dir, ADOPTED_FILE))), lab.name(model))


def _own_change(job: dict, jobs: dict[str, dict]) -> bool:
    """Whether overgear made the code job for itself: a loop did (`improve.speed_of`), or a scout that a loop asked for, which has its `label`; the second try of one is the first one's. The job of a person is a person's to
    carry."""
    while job.get("again_of") in jobs:
        job = jobs[job["again_of"]]
    found = scout._JOB_LABEL.fullmatch(job.get("label") or "")
    return bool(scout.read(found.group(1)).get("label") if found else improve.speed_of(job["id"]))


def _engine_changed(data: dict) -> bool:
    """Whether the engine is no longer the one that a carry was begun on: another pin, or other patches."""
    now_ = {found["name"]: found["sha256"] for found in trees.patch_files(trees._family(data["family"]).patch_dir, scout.patches(data["family"]))}
    return data["pin_from"] != trees.pin(data["family"]) or now_ != {entry["name"]: entry["sha256"] for entry in data["patches"] if entry["name"] != data["carry"]["patch"]}


def batch_of(data: dict) -> str | None:
    """The batch that a run of the bump is at: the final one, else that of the port of the carried patch; None before there is one."""
    return data["final"]["batch"] if data["final"] else data["batch"]


def _carries(lab: Lab, nights: list) -> Iterator[dict]:
    """First the carries that have begun, then the changes that measured faster and that no carry tried on the engine's pin of today. One that is in an engine, or that was taken out of it, is not carried again on any pin."""
    stopped = {step["bump"]: step["state"] == "stopped" for _, doc in nights for step in doc["steps"] if step["bump"]}
    root, begun, tried = bumpfile.bumps_root(), [], set()

    def item(job: str, family: str, pin: str, proof: dict, **more) -> dict:
        return _item("carry", job, "%s:%s" % (job, pin[:12]), lab.name(proof["model"]), family=family, **more)

    for name in sorted((name for name in (os.listdir(root) if os.path.isdir(root) else []) if bumpfile._BUMP_ID.fullmatch(name)), key=lambda name: int(name[1:])):
        with contextlib.suppress(*UNREADABLE):
            data = bumpfile.load(name)
            carried = data["carry"]
            if not carried:
                continue
            if data["state"] in bumpfile.REPLAY_STATES and _engine_changed(data):  # `bump` refuses to go on with it: the job is tried anew
                continue
            if data["state"] != "failed" or data["pin_from"] == trees.pin(data["family"]):
                tried.add(carried["job"])
            if data["state"] in (*bumpfile.REPLAY_STATES, "adopting") or data["state"] == "adopted" and not data["adopt"]["commit"]:
                held = lab.batches.get(batch_of(data)) or {"state": None}
                if (held["state"] != "paused" or stopped.get(name)) and _own_change(lab.jobs[carried["job"]], lab.jobs) and lab.measurable(carried["proof"]["model"]):
                    begun.append(item(carried["job"], data["family"], data["pin_from"], carried["proof"], bump=name, lift=held["state"] is not None and bool(stopped.get(name))))
    yield from begun
    for name, job in lab.jobs.items():
        if job["state"] != "passed" or name in tried or job["family"] not in trees.FAMILIES or trees.is_frozen(job["family"]):
            continue
        with contextlib.suppress(*UNREADABLE):
            if _own_change(job, lab.jobs):
                proof = bump._carry_proof(job)
                if lab.measurable(proof["model"]):
                    yield item(name, job["family"], trees.pin(job["family"]), proof, bump=None, lift=False)


def _begun(lab: Lab, nights: list, open_clues: list) -> Iterator[dict]:
    """The batches that are gone on with, when the models of their series can be measured: the campaign of a series says nothing of that, because the one that a scout made for a loop adopts nothing. A batch that says that
    it runs while nobody holds the lab was cut with the PC."""
    ours, stopped = set(), {}
    for _, doc in nights:
        for step in doc["steps"]:
            if step["batch"]:
                ours.add(step["batch"])
                stopped[step["batch"]] = step["state"] == "stopped"
    for made, _ in lab.campaigns.values():
        with contextlib.suppress(*UNREADABLE):
            doc = improve.load(os.path.join(made.dir, improve.IMPROVE_DIR)) or {"rounds": []}
            ours.update(entry["job"] for round_ in doc["rounds"] for entry in round_["plan"] or [] if (entry.get("job") or "").startswith("b"))
    repairs = {entry["fix"]["batch"] for entry in open_clues if entry.get("fix") and cluefix.job_of(entry)}
    held = os.path.isdir(batch.batch_root()) and batch._holder()
    for name, data in lab.batches.items():
        goes_on = data["state"] in ("new", "stopped") or data["state"] == "paused" and stopped.get(name) or data["state"] in ("running", "waiting") and not held
        if data["speed"] and all(entry["campaign"] in lab.left for entry in data["speed"]):
            continue
        if name not in ours | repairs or not goes_on or any(not lab.measurable(entry["spec"]["model_id"]) for entry in data["speed"]):
            continue
        yield _item("batch", name, name, lab.name(data["speed"][0]["spec"]["model_id"]) if data["speed"] else None, lift=bool(stopped.get(name)))


def _loops(lab: Lab) -> Iterator[dict]:
    for slug, (made, model) in lab.campaigns.items():
        with contextlib.suppress(*UNREADABLE):
            if made._improve_step() == "scripts/overgear improve " + slug:
                yield _item("loop", slug, slug, lab.name(model))


def _code_jobs(lab: Lab, speeds: dict) -> Iterator[dict]:
    """The jobs that a batch takes, together, and each of the others by itself."""
    busy = {name for data in lab.batches.values() if data["state"] != "done" for name in data["codes"]}
    taken = []
    for name, entry in speeds.items():
        state = lab.jobs[name]["state"]
        if name in busy or not (state == "new" or state == "passed" and not batch.entries_of(name)):
            continue
        refused = batch.refusal(name, entry)
        if refused:
            yield _item("jobs", name, name, lab.name(entry["spec"]["model_id"]), refused=refused)
        else:
            taken.append(name)
    if taken:
        yield _item("jobs", " ".join(taken), ",".join(taken), " e ".join(dict.fromkeys(lab.name(speeds[name]["spec"]["model_id"]) for name in taken)))


def another_brain(job: dict, brains: list[str]) -> str | None:
    """The first of `brains` that may work on the failed job (`code.again`), None when nobody may: a finding gets two brains, and a change that no driver works on has nothing for another one."""
    if job["state"] != "failed" or job["kind"] == "port" and job["drivers"] == [] or job.get("again_of") or code._made_again(job["id"]):
        return None
    return next((model for model in brains if not code._attempt_of(job, model)), None)


def _second_tries(lab: Lab, speeds: dict, brains: list[str]) -> Iterator[dict]:
    for name, entry in speeds.items():
        other = another_brain(lab.jobs[name], brains)
        if other:
            yield _item("again", name, name, lab.name(entry["spec"]["model_id"]), brain=other)


# ------------------------------------------------------------------ the repairs

def stage_of(entry: dict, jobs: dict[str, dict], brains: list[str]) -> tuple[str | None, str | None, bool]:
    """(what comes next for the open clue, the code job that it is about, whether it waits for a person instead). (None, None, False) while its job works or its batch is to be gone on with, and for a clue that no
    check raises any more."""
    nothing, person = (None, None, False), (None, None, True)
    if clues.is_gone(entry):
        return nothing
    if cluefix.fix_of(entry) not in (cluefix.REPLAY, cluefix.TEST) or cluefix.taken_back(entry, trees.REPO_ROOT):
        return person
    job = cluefix.job_of(entry)
    if job is None:
        return "fix", None, False
    if job["state"] == "passed":
        read = cluefix.reading_of(job)
        if read and read["verdict"] != "approve":  # before the commit is looked at: carried to each new one, it would find a reader that approves it
            return ("redo", job["id"], False) if read.get("findings") and cluefix.refusals(entry["id"]) < cluefix.REDOS else person
        if job["tree"]["pin"] != trees._git(trees.REPO_ROOT, "rev-parse", "HEAD").strip() and not cluefix._landed(trees.REPO_ROOT, job):
            return "carry", job["id"], False
        return (LAND if read else READ), job["id"], False
    if job["state"] == "failed":
        if job["kind"] == "port" and job["drivers"] == []:
            carried = [other for other in jobs.values() if other.get("clue") == entry["id"] and other["kind"] == "port" and other["drivers"] == [] and other["state"] == "failed"]
            return person if len(carried) >= CARRIES else ("fix", job["id"], False)
        return ("again", job["id"], False) if another_brain(job, brains) else person
    return person if job["state"] in batch.FINISHED else nothing


def open_clues() -> list[dict]:
    """The open clues in the order in which they are repaired: the errors of the program before the others, then the newest."""
    return sorted(sorted(clues.open_clues(clues.register_path()), key=lambda entry: entry["first_seen"]["at"], reverse=True), key=lambda entry: entry["kind"] != "job-error")


def _repairs(lab: Lab, open_: list, brains: list[str]) -> Iterator[dict]:
    for entry in open_:
        with contextlib.suppress(*UNREADABLE):
            stage, job, _ = stage_of(entry, lab.jobs, brains)
            if stage:
                more = {"brain": another_brain(lab.jobs[job], brains)} if stage == "again" else {}
                yield _item("repair", entry["id"], "%s:%s:%s" % (entry["id"], stage, job or "first"), stage=stage, job=job, **more)


def _officials(lab: Lab) -> Iterator[dict]:
    """The models that run on a written engine and that the newest release can run. With no network nothing is known of a release, and nothing waits."""
    written = [entry for entry in lab.registry.list() if entry["descriptor"].get("arch", "").startswith("fm-")]
    for job in archs.every() if written else []:
        with contextlib.suppress(*UNREADABLE, *archs.ERRORS, ValueError):
            file = job.read()["file"]
            entry = next((entry for entry in written if file and os.path.realpath(entry["path"]) == os.path.realpath(file)), None)
            commit = upgradearch.official(job) if entry else None
            if commit:
                yield _item("official", job.id, "%s:%s" % (job.id, commit[:12]), lab.name(entry["id"]), entry=entry["id"])


def waiting(config: dict, network: bool = True) -> list[dict]:
    """What a night has to do now, in its order. Nothing is written or started, but the mirror of llama.cpp, which is brought up to date once a day when a model runs on a written engine; without `network` that one is
    not asked for, and nothing is written at all."""
    lab, open_ = Lab(config), open_clues()
    speeds, brains, nights = lab.speeds(), brain.passed(config), every()
    rows = [*_adoptions(lab), *_checks(lab), *_carries(lab, nights), *_begun(lab, nights, open_), *_loops(lab), *_code_jobs(lab, speeds), *_second_tries(lab, speeds, brains), *_repairs(lab, open_, brains), *(_officials(lab) if network else ())]
    return [item for item in rows if item["what"] not in lab.left]


# ------------------------------------------------------------------ what waits for a person

def reason_of(job: dict) -> str:
    """Why a code job came to nothing, one of the four reasons, by its state and the record of its last attempt."""
    if job["state"] in ("refused", "escaped"):
        return NOT_PASSED
    result = code._read_result(job["id"], job["attempts"][-1]["n"]) if job["attempts"] else {}
    failed = [check for check in result.get("checks") or [] if not check.get("passed")]
    for check in failed:
        with contextlib.suppress(OSError, TypeError), open(check["log"], encoding="utf-8", errors="replace") as stream:
            if SLOWER_KERNEL in stream.read():
                return NOT_FASTER
    if failed:
        return NOT_PASSED
    return NOT_BUILT if result.get("build_log") else BROKEN


def chat_models(config: dict) -> list[str]:
    """The names of the installed models that answer in the chat: none that makes pictures or clips."""
    return [entry.get("name") or entry["id"] for entry in Registry(config["data_dir"]).list() if not entry["descriptor"].get("media")]


def for_a_person(config: dict) -> list[str]:
    """The sentences of what waits for a person, once each: the clues that no night goes on with, the code jobs of a loop that have no way on, what is left alone after two nights, and the engines of others that nobody has judged."""
    lab, says = Lab(config), []
    brains = brain.passed(config)
    register = clues.load_register(clues.register_path())["clues"]
    for entry in [*open_clues(), *(entry for entry in register if entry["status"] != clues.OPEN)]:
        if entry["id"] in lab.left:
            continue
        with contextlib.suppress(*UNREADABLE):
            back = cluefix.taken_back(entry, trees.REPO_ROOT)
            if back or entry["status"] == clues.OPEN and stage_of(entry, lab.jobs, brains)[2]:
                says.append(entry["italian"] + (" La correzione è stata tolta." if back else ""))
    for name, entry in lab.speeds().items():
        job = lab.jobs[name]
        if job["state"] in ("failed", "refused", "escaped") and not another_brain(job, brains) and not code._made_again(name):
            says.append("Un lavoro sul motore di %s non è riuscito: %s." % (lab.name(entry["spec"]["model_id"]), reason_of(job)))
    for step in left_out(every()).values():
        says.append("%s non è riuscito in due notti: %s. Ci riprovo dal %s." % (step["says"], step["reason"] or BROKEN, step["until"].strftime("%d/%m")))
    with contextlib.suppress(*strangers.ERRORS):
        says += strangers.for_a_person(chat_models(config))
    return list(dict.fromkeys(says))
