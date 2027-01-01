"""`outdated`: what is old in firemine, what it costs to bring each thing up to date, and the command that does it.

It is the answer to "aggiornalo": one screen in Italian, for the user and for a small model that drives. It changes nothing and starts nothing. It reads the files that the other commands leave (the pins of the build
scripts, the scout's mirrors, the records of bumps, batches, upgrades and nights, the clues, the recipes, the builds of the lab), so it needs no card and, without `--check-upstream`, no network: what
upstream has is what the mirrors knew when they were last fetched, and the page says when that was. With `--check-upstream` the mirrors are fetched first (`scout.mirror`, as `scout` does) and the engines of others are
looked for again when their week is over (`strangers.refresh`).

A thing that is old is a `Row`: what it is, one command, and what that costs. The rows stand in the order in which they are worth doing (`page`). After each command this one is run again: a bump that has begun shows
its own next step. What needs nothing now is said in one line each (`_quiet`), so that nobody looks for it.

A cost is measured where it can be: `took` reads how long the jobs of the same command lasted on this PC, from their files. The others are written here, each with where the figure comes from.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import statistics
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime

from firemine import config as firemine_config
from overgear import (bumpfile, bumpjudge, choose, cli, conditions, cookbook, drivers, enginetable, find, improve, jobs, knobs, leftovers, machine, nightwork, paths, scout, strangers, trees, upgrade,
                      upgradereport, variants)
from overgear.campaign import ADOPTED_FILE, Campaign

LOOK_DAYS = 7  # a mirror that was fetched longer ago says nothing sure of upstream; the engines of others are looked for as often (`strangers.DUE_DAYS`)
NO_CARD, CARD = "senza scheda", "con la scheda"
# Minutes that no job file says. The builds and `bump new`: the first ones of 2026-12-29 (bump p1: two builds with an empty compiler cache, and its checks on the card, 31 minutes in all).
BUILD_MIN, BUMP_NEW_MIN, BUMP_CHECKS_MIN = 15, 5, 30
SERIES_MIN, NUMERICS_MIN = 45, 20  # a model's part of a bump while no job file of this PC says it
FROM_DISK_MIN = 257  # one series on a model larger than the card and the RAM (`exams._takes_hours`)
KNOBS_DOC = os.path.join("overgear", "docs", "KNOBS.md")
# What the works of a night are called when they are counted, one and many.
NIGHT_WORDS = {"adopt": ("un avvio più veloce da adottare", "%d avvii più veloci da adottare"), "check": ("un controllo di un modello", "%d controlli di modelli"),
               "carry": ("una modifica più veloce da portare nel motore", "%d modifiche più veloci da portare nei motori"), "batch": ("un gruppo di prove a metà", "%d gruppi di prove a metà"),
               "loop": ("la ricerca di velocità di un modello", "la ricerca di velocità di %d modelli"), "jobs": ("una serie di lavori sui motori", "%d serie di lavori sui motori"),
               "again": ("un lavoro da ritentare", "%d lavori da ritentare"), "repair": ("un errore mio da riparare", "%d errori miei da riparare"),
               "official": ("un modello che può passare al motore ufficiale", "%d modelli che possono passare al motore ufficiale")}
# What is another now than when a lever was closed (`overgear.conditions`), from what it was to what it is.
CONDITIONS = {conditions.DISK: "il disco era %s e adesso è %s", conditions.DISK_SPEED: "il disco leggeva a %s GB al secondo e adesso a %s", conditions.RAM: "c'erano %s GiB di RAM liberi e adesso sono %s",
              conditions.CARD: "gli altri programmi tenevano %s MiB della scheda e adesso %s", conditions.QUEUE: "la scheda copiava con la coda %s e adesso con la coda %s", conditions.BUILD: "il motore è cambiato"}
QUEUES = {conditions.COMPUTE: "di calcolo", conditions.UNIVERSAL: "universale"}
# Why a build is not what the repository says (`variants.NotAsPinned.fault`).
FAULTS = {"pin": "è di un'altra versione", "patches": "non ha le modifiche che ci sono adesso", "unknown": "non si può sapere da che cosa è stato fatto"}
UPGRADES = {"asks": ("aspetta una tua risposta", "scripts/overgear upgrade --show %s"), "waits": ("aspetta qualcosa che ancora non c'è", "scripts/overgear upgrade --continue"),
            "paused": ("è fermo", "scripts/overgear resume")}

ERRORS = tuple(dict.fromkeys((*bumpfile.ERRORS, *improve.ERRORS, *upgrade.ERRORS, *strangers.ERRORS, *leftovers.ERRORS, firemine_config.ConfigError)))
_SHOWN = tuple(dict.fromkeys((OSError, KeyError, TypeError, *ERRORS, *nightwork.UNREADABLE)))  # what a record that is gone or half written raises: its row says so, and the others are shown


@dataclass(frozen=True)
class Row:
    says: str
    command: str
    cost: str


# ------------------------------------------------------------------ the words

def _day(moment: datetime | str) -> str:
    found = datetime.fromisoformat(moment) if isinstance(moment, str) else moment
    return found.strftime("%d/%m/%Y")


def _long(minutes: float) -> str:
    """Minutes as he says them."""
    if minutes < 1:
        return "meno di un minuto"
    if minutes < 90:
        return "%d minut%s" % (round(minutes), "o" if round(minutes) == 1 else "i")
    return "%d ore" % round(minutes / 60)


def _count(many: int, one: str, more: str) -> str:
    return one if many == 1 else more % many


def _and(words: Iterable[str]) -> str:
    words = list(words)
    return " e ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


# ------------------------------------------------------------------ what things cost

def took(command: str) -> list[float]:
    """The minutes of the jobs of this command that ended well on this PC, the shortest first."""
    found = []
    for path in paths.job_files():
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, IndexError), open(path, encoding="utf-8") as stream:
            job = json.load(stream)
            if job["argv"][0] == command and job["state"] == "done":
                found.append((datetime.fromisoformat(job["finished"]) - datetime.fromisoformat(job["started"])).total_seconds() / 60)
    return sorted(found)


def usual(command: str, otherwise: float) -> float:
    """The median of `took`, `otherwise` when no job says it."""
    return statistics.median(took(command) or [otherwise])


def _bump_minutes(models: Iterable[str], config: dict) -> float:
    """What `bump run` takes for these models: the builds and the checks, and for each model a series and its numerics."""
    models = list(models)
    larger = [model for model in models if _from_disk(model, config)]
    each = usual("series", SERIES_MIN) + usual("numerics-run", NUMERICS_MIN)
    return BUMP_CHECKS_MIN + each * (len(models) - len(larger)) + FROM_DISK_MIN * len(larger)


def _from_disk(model: str, config: dict) -> bool:
    entry = nightwork.Registry(config["data_dir"]).get(model)
    return bool(entry) and find.fit(entry["descriptor"]["bytes"]["files"], *find.machine_bytes(config)) == "disk"


# ------------------------------------------------------------------ the engines

@dataclass(frozen=True)
class Engine:
    """How a family stands beside its upstream, as the mirror knew it when it was fetched last."""
    family: str
    models: dict[str, str]  # each registered model that runs on it, and the engine of the family that runs it
    here: str  # the pin, as its release is called, with its day
    newest: dict | None  # the newest release after the pin: `name`, `sha`, `date`
    commits: int | None  # the commits of the branch after the pin; None when no mirror can say
    looked: datetime | None  # when the mirror was fetched last


def looked(family: str) -> datetime | None:
    """When the family's mirror was fetched last, None when there is none."""
    times = []
    for name in ("FETCH_HEAD", "packed-refs"):  # a mirror that was cloned and never fetched has no FETCH_HEAD
        with contextlib.suppress(OSError):
            times.append(os.path.getmtime(os.path.join(scout.mirror_path(family), name)))
    return datetime.fromtimestamp(max(times)).astimezone() if times else None


def engine(family: str, config: dict) -> Engine:
    pin, mirror, pattern, seen = trees.pin(family), scout.mirror_path(family), enginetable.FAMILIES[family].release, looked(family)
    here, newest, commits = pin[:9], None, None

    def ask(*words: str) -> str | None:
        done = scout._run(mirror, *words, offline=True)
        return done.stdout.strip() if done.returncode == 0 else None

    if seen:
        names = [name for name in (ask("tag", "--points-at", pin) or "").split() if re.search(pattern, name)]
        date = ask("log", "-1", "--no-show-signature", "--format=%cI", pin)
        here = "%s%s" % (names[0] if names else here, " del %s" % _day(date) if date else "")
        counted = ask("rev-list", "--count", "--first-parent", "%s..refs/heads/%s" % (pin, scout.branch(mirror, scout.table(family)["branch"])))
        commits = int(counted) if counted else None
        tags = bumpfile._tags_after(mirror, pin, re.compile(pattern)) if date else []
        newest = tags[-1] if tags else None
    return Engine(family, {entry["id"]: name for entry, name in bumpfile._entries_on(config, family)}, here, newest, commits, seen)


def _bumps() -> list[dict]:
    """The records of the bumps, the newest first."""
    root, found = bumpfile.bumps_root(), []
    for name in sorted((name for name in (os.listdir(root) if os.path.isdir(root) else []) if bumpfile._BUMP_ID.fullmatch(name)), key=lambda name: -int(name[1:])):
        with contextlib.suppress(bumpfile.BumpError):
            found.append(bumpfile.load(name))
    return found


def _begun(data: dict, config: dict) -> Row | None:
    """The next step of a bump that has begun, None for one that has ended."""
    name, family = data["id"], data["family"]
    what = "%s: ho cominciato il passaggio %s" % (family, "di una modifica al motore" if data["carry"] else "alla %s" % data["ref"])
    if data["state"] == "adopted" and not data["adopt"]["commit"]:
        return Row("%s, e manca solo di salvarlo nel repository" % what, "scripts/overgear bump commit %s" % name, "meno di un minuto, %s" % NO_CARD)
    if data["state"] in ("adopting", "undoing"):
        return Row("%s, e si è interrotto a metà" % what, "scripts/overgear bump %s %s" % ("adopt" if data["state"] == "adopting" else "undo", name), "%s, %s" % (_long(BUILD_MIN), NO_CARD))
    if data["state"] not in bumpfile.REPLAY_STATES:
        return None
    if data["final"] and data["final"]["series"]:
        if not bumpjudge.adoptable(data):
            return Row("%s: è stato misurato e va bene" % what, "scripts/overgear bump adopt %s" % name, "%s, %s" % (_long(BUILD_MIN), NO_CARD))
        return Row("%s: è stato misurato e non si può adottare così, il comando dice perché" % what, "scripts/overgear bump show %s" % name, "meno di un minuto, %s" % NO_CARD)
    models = [] if data["carry"] else bumpfile.models_on(config, family)
    return Row("%s: va costruito e misurato" % what, " ".join(["scripts/overgear bump run %s" % name, *("--model %s" % model for model in models)]),
               "circa %s, %s" % (_long(_bump_minutes(models, config)), CARD))


def _newer(found: Engine, bumps: list[dict], config: dict) -> Row | None:
    """The row of a newer release of an engine that a model uses; None while a bump of it is under way, and for the release that a bump tried from this pin."""
    if not (found.models and found.newest and found.family in bumpfile.TAG_PATTERNS):
        return None
    of_it = [data for data in bumps if data["family"] == found.family and not data["carry"]]
    if any(_begun(data, config) for data in of_it) or any(data["pin_from"] == trees.pin(found.family) and data["pin_to"] == found.newest["sha"] for data in of_it):
        return None
    return Row("%s: qui gira la %s, è uscita la %s del %s%s; %s" % (found.family, found.here, found.newest["name"], _day(found.newest["date"]),
                                                                   " (%d modifiche)" % found.commits if found.commits else "", _count(len(found.models), "lo usa un modello", "lo usano %d modelli")),
               "scripts/overgear bump new %s" % found.family,
               "%s, %s; poi costruirla e misurarla, circa %s, %s" % (_long(BUMP_NEW_MIN), NO_CARD, _long(_bump_minutes(found.models, config)), CARD))


def _not_as_built(found: Engine, config: dict) -> Iterator[Row]:
    """The engines that a model runs on whose build is not made of the pin and the patches that the repository has now (`variants.pinned_stamp`)."""
    for name in dict.fromkeys(found.models.values()):
        try:
            variants.pinned_stamp(name, bumpfile._built_executable(config, name))
        except variants.NotAsPinned as error:
            backend = enginetable.ENGINES[name].backend
            yield Row("%s: il motore costruito %s" % (name, FAULTS[error.fault]), "scripts/%s%s" % (os.path.basename(trees.FAMILIES[found.family].build_script), " --backend %s" % backend if backend else ""),
                      "circa %s, %s; il motore in uso cambia al prossimo avvio del modello" % (_long(BUILD_MIN), NO_CARD))


# ------------------------------------------------------------------ what waits

def _stopped() -> Iterator[Row]:
    """What he stopped, or what waits for his word."""
    if (held := jobs.paused())["at"] and not held.get("resumed"):
        yield Row("overgear è fermo dal %s" % _day(held["at"]), "scripts/overgear resume", "riparte da dov'era")
        return
    for made in upgrade._every():
        with contextlib.suppress(upgrade.UpgradeError):
            doc = made.read()
            if doc["state"] in UPGRADES:
                says, command = UPGRADES[doc["state"]]
                yield Row("%s: l'aggiunta %s" % (upgradereport.title(doc), says), command % doc["id"] if "%s" in command else command, "un momento, %s" % NO_CARD)


def _night(waiting: list[dict]) -> Iterator[Row]:
    """One row for all that a night does by itself."""
    kinds = dict.fromkeys(item["kind"] for item in waiting)
    if kinds:
        many = {kind: sum(item["kind"] == kind for item in waiting) for kind in kinds}
        yield Row("Lavori che faccio da solo di notte: %s" % _and(_count(many[kind], *NIGHT_WORDS[kind]) for kind in kinds), "scripts/overgear night",
                  "al massimo %s, %s; parte da solo alle 2" % (_long(240), CARD))


def _for_him(entries: list[dict], waiting: list[dict]) -> Iterator[Row]:
    """The open clues that no night goes on with."""
    alone = {item["what"] for item in waiting if item["kind"] == "repair"}
    left = [entry for entry in entries if entry["id"] not in alone]
    if left:
        yield Row(_count(len(left), "Un indizio aperto che nessuna notte risolve", "%d indizi aperti che nessuna notte risolve"), "scripts/overgear clues list --open", "un momento, %s" % NO_CARD)


# ------------------------------------------------------------------ what was closed under other conditions

def _another(name: str, then, here) -> str:
    """A condition that is another one now, in the words of the page."""
    if name == conditions.BUILD:
        return CONDITIONS[name]
    return CONDITIONS[name] % tuple(choose._number(each, 1) if isinstance(each, float) else QUEUES.get(each, each) for each in (then, here))


def _other_conditions(config: dict, waiting: list[dict]) -> Iterator[Row]:
    """A row for each adopted model that is here whose recipe closed something on the engine that it runs on, or has single runs alone, under other conditions than those of now (`improve.reopened`)."""
    alone = {item["what"] for item in waiting if item["kind"] == "loop"}
    for key, entries in cookbook.recipes(trees.REPO_ROOT):
        for slug in (entry["campaign"] for entry in entries if os.path.isdir(os.path.join(paths.campaign_root(), entry["campaign"]))):
            made = Campaign.open(paths.campaign_root(), slug)
            adopted = made._read_json(*ADOPTED_FILE.split("/")) or {}
            model = (adopted.get("arm") or {}).get("model_id")
            found = improve.reopened(made, key["engine"], config) if (adopted.get("start") or {}).get("engine") == key["engine"] and drivers.startable(config, model) else []
            if found:
                changes = {name: each for item in found for name, each in item["changed"].items()}
                yield Row("%s: %s (%s), perché %s" % (nightwork.Registry(config["data_dir"]).get(model)["name"], _count(len(found), "una prova da rifare", "%d prove da rifare"), _and(item["lever"].removeprefix("arm ") for item in found),
                                                        _and(_another(name, *each) for name, each in changes.items())), "scripts/overgear improve %s" % slug,
                          "%s, %s; %s" % ("almeno %s" % _long(FROM_DISK_MIN) if _from_disk(model, config) else "circa %s" % _long(usual("improve", improve.DEFAULT_BUDGET_MINUTES)), CARD,
                                          "lo faccio anche da solo di notte" if slug in alone else "di notte non parte da solo"))


# ------------------------------------------------------------------ the files

def _files(config: dict) -> Iterator[Row]:
    """The files that are made from others and are not what would be made now."""
    with open(os.path.join(trees.REPO_ROOT, KNOBS_DOC), encoding="utf-8") as stream:
        if stream.read() != knobs.markdown():
            yield Row("KNOBS.md non dice più quello che dicono le tabelle delle impostazioni", "scripts/overgear knobs --markdown > %s" % KNOBS_DOC, "meno di un minuto, %s" % NO_CARD)
    learned = cookbook.news(cookbook.every_lesson(trees.REPO_ROOT, lambda text: None), trees.REPO_ROOT)
    if learned:
        names = dict.fromkeys(entry["campaign"] for _, entry in learned)
        yield Row("Le ricette non hanno ancora le ultime misure di %s" % _and(names), "scripts/overgear cookbook learn --all", "meno di un minuto, %s; anche la notte le scrive" % NO_CARD)
    why = _other_machine()
    if why:
        yield Row("Le misure di questo PC sono di prima di un cambiamento (%s)" % why, "scripts/overgear machine", "circa 5 minuti, %s" % CARD)


def _other_machine() -> str | None:
    """Why no facts of this PC as it is now are on the disk (`machine.stale`, of the newest that there are); None when they are, and when there never were any."""
    directory = os.path.join(paths.lab_root(), "machine")
    own = machine.key_sha(machine.read_key()) + ".json"
    if not os.path.isdir(directory) or os.path.exists(os.path.join(directory, own)):
        return None
    newest = machine._newest_other(directory, own, "/")
    return newest and newest["why"] and newest["why"].partition(": ")[2]


def _space(now: float) -> Iterator[Row]:
    builds = leftovers.builds(now)
    if builds:
        yield Row("%s, %d GB in tutto" % (_count(len(builds), "Una prova vecchia che nessuno usa", "%d prove vecchie che nessuno usa"), round(sum(item["bytes"] for item in builds) / 1e9)),
                  "scripts/overgear clean", "meno di un minuto, %s; prima mostra la lista e non toglie niente" % NO_CARD)


# ------------------------------------------------------------------ the page

def _old_looks(engines: list[Engine], now: float) -> Iterator[Row]:
    """The mirrors of the engines in use that were fetched too long ago."""
    old = [found for found in engines if found.models and not trees.is_frozen(found.family) and (found.looked is None or now - found.looked.timestamp() > LOOK_DAYS * 86400)]
    if old:
        yield Row("Non so che cosa è uscito di nuovo per %s" % _and("%s (%s)" % (found.family, "guardato il %s" % _day(found.looked) if found.looked else "mai guardato") for found in old),
                  "scripts/overgear outdated --check-upstream", "circa 2 minuti, con la rete, %s" % NO_CARD)


def _guarded(what: str, made: Callable[[], Iterable[Row]]) -> list[Row]:
    """The rows of one part. One that cannot be read is a row that says so: the others are shown."""
    try:
        return list(made())
    except _SHOWN as error:
        return [Row("%s: non riesco a leggere come sta (%s)" % (what, error), "scripts/overgear status", "un momento, %s" % NO_CARD)]


def page(config: dict, now: float, network: bool = False) -> tuple[list[Row], list[str]]:
    """The rows, what is worth doing first before the others, and the sentences of what needs nothing now."""
    engines, broken = [], []
    for family in trees.FAMILIES:
        try:
            engines.append(engine(family, config))
        except _SHOWN as error:
            broken.append(Row("%s: non riesco a leggere come sta (%s)" % (family, error), "scripts/overgear scout %s" % family, "circa 2 minuti, con la rete, %s" % NO_CARD))
    bumps, entries = _bumps(), nightwork.open_clues()
    waiting: list[dict] = []

    def of_the_night() -> Iterator[Row]:
        waiting.extend(nightwork.waiting(config, network))
        return _night(waiting)

    night = _guarded("I lavori della notte", of_the_night)
    carried = {item.get("bump") for item in waiting}
    rows = [*_guarded("Quello che è fermo", _stopped), *broken,
            *(row for found in engines for row in _guarded(found.family, lambda found=found: _not_as_built(found, config))),
            *(row for data in bumps if data["id"] not in carried for row in _guarded("Il passaggio %s" % data["id"], lambda data=data: filter(None, [_begun(data, config)]))),
            *(row for found in engines for row in _guarded(found.family, lambda found=found: filter(None, [_newer(found, bumps, config)]))),
            *night, *_guarded("Le prove fatte in altre condizioni", lambda: _other_conditions(config, waiting)), *_guarded("Gli indizi", lambda: _for_him(entries, waiting)), *_old_looks(engines, now), *_guarded("I file che si generano", lambda: _files(config)),
            *_guarded("Le prove vecchie", lambda: _space(now))]
    return rows, _quiet(engines, bumps, config, now)


def _quiet(engines: list[Engine], bumps: list[dict], config: dict, now: float) -> list[str]:
    """What needs nothing now, a sentence each: an engine with nothing newer or that nobody uses, one that stays where it is, one that a person moves, and what waits for a day."""
    says = []
    idle = [found for found in engines if not found.models and not trees.is_frozen(found.family)]
    if idle:
        says.append("Nessun modello usa %s: aggiornarli non serve." % _and(found.family for found in idle))
    for found in engines:
        if trees.is_frozen(found.family):
            says.append("%s resta alla %s per scelta: le sue modifiche sono scritte per quella." % (found.family, found.here))
        elif found.models and found.family in trees.REVIEWED_FAMILIES:
            news = "è fermo alla %s" % found.here if not found.commits else "è alla %s, e il suo autore ha scritto altre %d modifiche" % (found.here, found.commits)
            says.append("%s %s: cambia solo dopo un controllo di sicurezza scritto in %s." % (found.family, news, trees.review_where(found.family)))
        elif found.models and not found.newest and found.looked:
            says.append("%s è alla %s, l'ultima uscita." % (found.family, found.here))
        elif found.models and found.newest:
            tried = next((data for data in bumps if data["family"] == found.family and data["pin_to"] == found.newest["sha"] and data["state"] in ("failed", "undone")), None)
            if tried:
                says.append("%s: la %s è già stata provata il %s e non è rimasta; aspetto la prossima." % (found.family, found.newest["name"], _day(tried["created"])))
    days: dict[str, list[str]] = {}
    with contextlib.suppress(*strangers.ERRORS):
        for name, day in strangers.put_off(clock=lambda: now):
            days.setdefault(day, []).append(name)
    says += ["%s: motori di altri che riguardo dal %s." % (_and(names), _day(day)) for day, names in sorted(days.items())]
    for step in nightwork.left_out(nightwork.every()).values():
        says.append("%s: non è riuscito in due notti, ci riprovo dal %s." % (step["says"], _day(step["until"])))
    seen = [found.looked for found in engines if found.looked and found.models]
    if seen:
        says.append("Le novità dei motori sono quelle viste il %s; con --check-upstream guardo di nuovo." % _day(min(seen)))
    return says


def text(rows: list[Row], quiet: list[str], day: str) -> str:
    lines = ["Che cosa è vecchio in firemine, %s. Qui guardo soltanto, non cambio niente." % day, ""]
    if not rows:
        lines.append("Niente: è tutto aggiornato.")
    for number, row in enumerate(rows, 1):
        lines += ["%2d. %s." % (number, row.says.rstrip(".")), "    %s" % row.command, "    costa: %s" % row.cost]
    lines += ["", *("- " + sentence for sentence in quiet)]
    if rows:
        lines += ["", "next: %s" % rows[0].command, "Dopo ogni comando rilancia scripts/overgear outdated: dice il passo che viene."]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the command

def _look_upstream(config: dict, note: Callable[[str], None]) -> None:
    """Fetch the mirror of every upstream once, and look for the engines of others when it is time. One that does not answer is said, and what was known of it stands."""
    for family in {trees.mirror_name(family): family for family in reversed(trees.FAMILIES)}.values():
        try:
            scout.mirror(family, note)
        except (scout.ScoutError, trees.TreeError, OSError) as error:
            note("%s: %s" % (family, error))
    for line in strangers.refresh(nightwork.chat_models(config)):
        note(line)


def _cmd_outdated(args) -> int:
    config, now = firemine_config.load(), time.time()
    if args.check_upstream:
        _look_upstream(config, print)
        print()
    print(text(*page(config, now, network=args.check_upstream), _day(datetime.fromtimestamp(now))), end="")
    return 0


def register(subparsers) -> None:
    parser = cli.add_command(subparsers, "outdated", "what is old (engines, builds, work that waits, generated files, disk space), what each step costs and the command that does it; changes nothing",
                             cli.guarded(_cmd_outdated, ERRORS))
    parser.add_argument("--check-upstream", action="store_true", help="look on the network first for what upstream has now (without it: what was known at the last look)")
